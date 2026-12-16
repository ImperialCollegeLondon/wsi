"""Record every top-level distribution call of a Python WSIMOD run.

`trace_calls` runs a model with the same loop as `Model.run` and records each
`push_distributed` / `pull_distributed` call made by node code (not the
nested ones a junction makes while forwarding), with:

- the caller, direction, `of_type`, tag, and the amount pushed or pulled;
- the reply;
- the state of the call's footprint before and after: the flows of every
  arc on its routes, and the state of every receiver those routes end at.

Each call can then be replayed through the kernels from a blank network
state holding only the footprint, and compared with Python's result.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np

from wsimod.compiled import network as nw


@dataclass
class Call:
    t: int
    caller: str
    direction: str
    of_type: Any
    tag: Any
    amount: np.ndarray  # pushed VQIP, or pulled volume (shape ())
    reply: np.ndarray
    arcs: Tuple[int, ...]  # footprint arcs
    rows: Dict[str, Tuple[int, ...]]  # footprint receiver rows per group
    before: Dict
    after: Dict


@dataclass
class CallTrace:
    calls: List[Call] = field(default_factory=list)


def footprint(net: nw.NetIndex, cs: nw.CallSite):
    """Arcs and receiver rows a call can touch."""
    t = net.table(cs.direction, cs.tag)
    spare = len(net.arcs)
    used = sorted({int(a) for a in np.ravel(cs.arcs) if a != spare})
    arcs, rows = set(), {}
    for a in used:
        arcs |= {int(x) for x in t["arcs"][a, : t["length"][a]]}
        node = int(t["terminal"][a])
        for kind in (t["check"][a], t["set"][a]):
            group = nw.KIND_GROUP.get(kind)
            if group is not None:
                rows.setdefault(group, set()).add(int(net.local[group][node]))
    return tuple(sorted(arcs)), {g: tuple(sorted(r)) for g, r in rows.items()}


def read_footprint(net, model, arcs, rows):
    out = {"arcs": nw.read_arcs(net, model, arcs)}
    for g, r in rows.items():
        out[g] = nw.read_rows(net, model, g, r)
    return out


@contextmanager
def recording(model, net: nw.NetIndex, trace: CallTrace, step=None):
    """Record top-level distribution calls of `model`'s nodes into `trace`.

    `step["t"]` (if given) is stored as each call's timestep.
    """
    layout = net.layout
    step = step if step is not None else {"t": -1}
    sites: Dict[tuple, Tuple[nw.CallSite, tuple, dict]] = {}
    depth = [0]

    def site(caller, direction, of_type, tag):
        key = (caller, direction, repr(of_type), repr(tag))
        if key not in sites:
            cs = net.call_site([caller], direction, of_type, tag)
            sites[key] = (cs,) + footprint(net, cs)
        return sites[key]

    def wrap(node, direction, original):
        def distributed(vqip, of_type=None, tag="default"):
            top = depth[0] == 0
            if top:
                cs, arcs, rows = site(node.name, direction, of_type, tag)
                before = read_footprint(net, model, arcs, rows)
                amount = (
                    layout.to_array(vqip)
                    if direction == "push"
                    else np.asarray(float(vqip["volume"]))
                )
            depth[0] += 1
            try:
                reply = original(vqip, of_type=of_type, tag=tag)
            finally:
                depth[0] -= 1
            if top:
                trace.calls.append(
                    Call(
                        step["t"],
                        node.name,
                        direction,
                        of_type,
                        tag,
                        amount,
                        layout.to_array(reply),
                        arcs,
                        rows,
                        before,
                        read_footprint(net, model, arcs, rows),
                    )
                )
            return reply

        return distributed

    patched = []
    for node in model.nodes.values():
        node.push_distributed = wrap(node, "push", node.push_distributed)
        node.pull_distributed = wrap(node, "pull", node.pull_distributed)
        patched.append(node)
    try:
        yield trace
    finally:
        for node in patched:
            del node.push_distributed
            del node.pull_distributed


def trace_calls(model, net: nw.NetIndex, dates, max_calls=None) -> CallTrace:
    """Run `model` over `dates` (as `Model.run` does), recording its calls."""
    trace = CallTrace()
    step = {"t": -1}
    with recording(model, net, trace, step):
        for t, date in enumerate(dates):
            step["t"] = t
            for node in model.nodelist:
                node.t = date
                node.monthyear = date.to_period("M")
            for item in model.orchestration:
                for node_type, function in item.items():
                    for node in model.nodes_type.get(node_type, {}).values():
                        getattr(node, function)()
            for name in model.river_discharge_order:
                model.nodes[name].distribute()
            for node in model.nodes.values():
                node.end_timestep()
            for arc in model.arcs.values():
                arc.end_timestep()
            if max_calls is not None and len(trace.calls) >= max_calls:
                break
    return trace
