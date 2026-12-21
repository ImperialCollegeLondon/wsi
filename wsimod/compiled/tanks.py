"""Tank, ResidenceTank and QueueTank as array operations.

Each function reproduces the `wsimod.nodes.tanks` method it is named after,
with the same floating-point operations in the same order. Arrays have the
VQIP on the last axis and broadcast over leading axes (a batch of tanks).
Functions return new arrays; nothing is modified in place.

QueueTank state is a dict:

- `storage`, `active`: (..., L), WSIMOD's `storage` and `active_storage`;
- `queue`: (..., Q, L), the internal `AltQueueArc`'s queue, slot = travel
  time left;
- `present`: (..., Q) bool, whether WSIMOD's queue dict has that key. Adding
  to a missing key sets it rather than summing with an empty VQIP, and the
  two differ in the last bit of non-additive pollutants;
- `flow_in`: (...,), the internal arc's `flow_in` this timestep, which
  limits pushes once it nears the arc's (unbounded) capacity.

Q is static: at least 2 (WSIMOD starts with keys 0 and 1) and more than the
longest travel time any push uses.
"""

import jax.numpy as jnp

from . import vqip as vq
from .layout import VQIPLayout


def _where(mask, a, b):
    """where() broadcasting a per-store mask over trailing axes."""
    mask = jnp.asarray(mask)
    a, b = jnp.asarray(a), jnp.asarray(b)
    extra = max(a.ndim, b.ndim) - mask.ndim
    return jnp.where(mask.reshape(mask.shape + (1,) * extra), a, b)


def changed_volume(vol, v):
    """The volume `v_change_vqip(t, v)` returns for a VQIP of volume `vol`.

    WSIMOD scales by `v / vol`, so the result is `vol * (v / vol)`, which can
    differ from v in the last bit.
    """
    positive = vol > 0
    ratio = jnp.where(positive, v / jnp.where(positive, vol, 1.0), 0.0)
    return jnp.where(positive, vol * ratio, v)


# ----------------------------------------------------------------------------
# Tank
# ----------------------------------------------------------------------------


def get_avail(layout: VQIPLayout, S, request=None):
    """`Tank.get_avail(vqip)`; `request` is the volume (None for all)."""
    if request is None:
        return S
    return vq.v_change(layout, S, jnp.minimum(S[..., 0], request))


def get_excess(layout: VQIPLayout, S, capacity, request=None):
    """`Tank.get_excess(vqip)`; `request` is the volume (None for no limit)."""
    vol = jnp.maximum(capacity - S[..., 0], 0.0)
    if request is not None:
        vol = jnp.minimum(request, vol)
    return vq.v_change(layout, S, vol)


def push_storage(layout: VQIPLayout, S, capacity, x, force=False):
    """`Tank.push_storage(x, force)` -> (S, reply)."""
    if force:
        return vq.sum_(layout, S, x), jnp.zeros_like(x)
    excess = get_excess(layout, S, capacity)[..., 0]
    reply = vq.v_change(layout, x, jnp.maximum(x[..., 0] - excess, 0.0))
    entered = vq.v_change(layout, x, x[..., 0] - reply[..., 0])
    return vq.sum_(layout, S, entered), reply


def pull_storage(layout: VQIPLayout, S, request):
    """`Tank.pull_storage({'volume': request})` -> (S, reply)."""
    nonzero = S[..., 0] != 0
    reply = vq.v_change(layout, S, jnp.minimum(request, S[..., 0]))
    S2 = vq.extract(layout, S, reply)
    return _where(nonzero, S2, S), _where(nonzero, reply, 0.0)


def pull_pollutants(layout: VQIPLayout, S, x):
    """`Tank.pull_pollutants(x)` -> (S, x capped by storage)."""
    c = layout.conserved
    x = jnp.asarray(x)
    x = x.at[..., c].set(jnp.minimum(S[..., c], x[..., c]))
    return vq.extract(layout, S, x), x


def pull_ponded(layout: VQIPLayout, S, capacity):
    """`Tank.pull_ponded()` -> (S, ponded)."""
    return pull_storage(layout, S, jnp.maximum(S[..., 0] - capacity, 0.0))


def evaporate(layout: VQIPLayout, S, evap):
    """`Tank.evaporate(evap)` -> (S, evaporated)."""
    evap = jnp.minimum(evap, S[..., 0])
    return vq.v_distill(layout, S, evap), evap


def pull_outflow(layout: VQIPLayout, S, residence_time):
    """`ResidenceTank.pull_outflow()` -> (S, outflow)."""
    outflow = vq.v_change(layout, S, S[..., 0] / residence_time)
    return pull_storage(layout, S, outflow[..., 0])


# ----------------------------------------------------------------------------
# QueueTank
# ----------------------------------------------------------------------------


def queue_init(layout: VQIPLayout, storage, n_slots, shape=()):
    """A new QueueTank's state (`QueueTank.__init__`; the queue starts empty)."""
    shape = tuple(shape)
    present = jnp.zeros(shape + (n_slots,), dtype=bool).at[..., :2].set(True)
    storage = jnp.broadcast_to(storage, shape + (layout.size,))
    return {
        "storage": storage,
        "active": storage,
        "queue": jnp.zeros(shape + (n_slots, layout.size)),
        "present": present,
        "flow_in": jnp.zeros(shape),
    }


def _slot(state, t):
    """One-hot (..., Q) mask of queue slot t (an int or int array)."""
    n_slots = state["present"].shape[-1]
    return jnp.arange(n_slots) == jnp.asarray(t)[..., None]


def _update_queue(layout, state):
    """`AltQueueArc.update_queue` (backflow enabled) for a QueueTank's own arc.

    The out port is the tank itself, whose `push_set` takes everything, so
    slot 0 moves to active storage.
    """
    q = state["queue"]
    active = vq.sum_(layout, state["active"], q[..., 0, :])
    return {**state, "active": active, "queue": q.at[..., 0, :].set(0.0)}


def queue_push_storage(
    layout: VQIPLayout, state, capacity, x, time, accuracy, arc_capacity, force=False
):
    """`QueueTank.push_storage(x, time, force)` -> (state, reply).

    `time` is the extra travel time (the tank's `number_of_timesteps` must be
    added by the caller). `accuracy` is FLOAT_ACCURACY; `arc_capacity` the
    internal arc's capacity (UNBOUNDED_CAPACITY in WSIMOD).
    """
    if force:
        return {
            **state,
            "storage": vq.sum_(layout, state["storage"], x),
            "active": vq.sum_(layout, state["active"], x),
        }, jnp.zeros_like(x)

    S = state["storage"]
    vol = x[..., 0]
    # Internal arc: Arc.get_excess(push) with QueueTank.push_check(x).
    tank_excess = changed_volume(S[..., 0], jnp.maximum(capacity - S[..., 0], 0.0))
    node_excess = jnp.minimum(vol, tank_excess)
    pipe_excess = arc_capacity - state["flow_in"]
    excess = changed_volume(node_excess, jnp.minimum(pipe_excess, node_excess))
    not_pushed = vq.v_change(layout, x, jnp.maximum(vol - excess, 0.0))
    entering = vq.extract(layout, x, not_pushed)

    # enter_queue: flow_in grows by the average flow; the slot is summed into
    # (or set, if WSIMOD's dict has no such key yet).
    onehot = _slot(state, time)
    q, present = state["queue"], state["present"]
    current = jnp.sum(jnp.where(onehot[..., None], q, 0.0), axis=-2)
    exists = jnp.any(onehot & present, axis=-1)
    new_slot = _where(exists, vq.sum_(layout, current, entering), entering)
    queued = {
        **state,
        "queue": jnp.where(onehot[..., None], new_slot[..., None, :], q),
        "present": present | onehot,
        "flow_in": state["flow_in"] + entering[..., 0] / (time + 1),
    }
    queued = _update_queue(layout, queued)
    # Backflow is always empty (the tank accepts all), but WSIMOD still sums.
    reply_arc = vq.sum_(layout, not_pushed, jnp.zeros_like(not_pushed))

    # QueueArc.send_push_request returns early below FLOAT_ACCURACY, before
    # entering the queue.
    tiny = vol < accuracy
    state = {
        k: _where(tiny, state[k], queued[k]) if k != "present" else None for k in state
    }
    state["present"] = jnp.where(tiny[..., None], present, queued["present"])
    reply = _where(tiny, 0.0, reply_arc)

    entered = vq.v_change(layout, x, vol - reply[..., 0])
    state["storage"] = vq.sum_(layout, S, entered)
    return state, reply


def queue_get_avail(layout: VQIPLayout, state):
    """`QueueTank.get_avail()`: the active storage."""
    return state["active"]


def queue_pull_storage(layout: VQIPLayout, state, request):
    """`QueueTank.pull_storage({'volume': request})` -> (state, reply)."""
    A = state["active"]
    reply = vq.v_change(layout, A, jnp.minimum(request, A[..., 0]))
    return {
        **state,
        "active": vq.extract(layout, A, reply),
        "storage": vq.extract(layout, state["storage"], reply),
    }, reply


def queue_pull_storage_exact(layout: VQIPLayout, state, x):
    """`QueueTank.pull_storage_exact(x)` -> (state, reply)."""
    c = layout.conserved
    A = state["active"]
    x = jnp.asarray(x)
    reply = x.at[..., c].set(jnp.minimum(x[..., c], A[..., c]))
    return {
        **state,
        "active": vq.extract(layout, A, reply),
        "storage": vq.extract(layout, state["storage"], reply),
    }, reply


def queue_pull_ponded(layout: VQIPLayout, state, capacity):
    """`QueueTank.pull_ponded()` (Tank's, using QueueTank.pull_storage)."""
    ponded = jnp.maximum(state["storage"][..., 0] - capacity, 0.0)
    return queue_pull_storage(layout, state, ponded)


def queue_update(layout: VQIPLayout, state):
    """`internal_arc.update_queue()`, as Sewer.make_discharge calls it."""
    return _update_queue(layout, state)


def queue_end_timestep(layout: VQIPLayout, state):
    """`QueueTank._end_timestep`: shift the queue, then release slot 0."""
    q, present = state["queue"], state["present"]
    n_slots = present.shape[-1]
    # AltQueueArc.end_timestep: for each i, if key i+1 exists, slot i takes
    # slot i+1's old contents and slot i+1 is emptied (both keys then exist).
    nxt = jnp.concatenate([present[..., 1:], jnp.zeros_like(present[..., :1])], -1)
    shifted = jnp.concatenate([q[..., 1:, :], jnp.zeros_like(q[..., :1, :])], -2)
    emptied = present & (jnp.arange(n_slots) >= 1)
    new_q = jnp.where(nxt[..., None], shifted, jnp.where(emptied[..., None], 0.0, q))
    new_q = new_q.at[..., 0, :].set(vq.sum_(layout, q[..., 0, :], q[..., 1, :]))
    state = {
        **state,
        "queue": new_q,
        "present": present | nxt,
        "flow_in": jnp.zeros_like(state["flow_in"]),
    }
    return _update_queue(layout, state)
