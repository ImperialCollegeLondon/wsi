"""Record what the Land kernel needs from a Python WSIMOD run.

`trace_land` runs a model with the same loop as `Model.run` (minus results
and mass-balance checks) and records, at every timestep:

- the state of every Land (surfaces, nutrient pools, residence tanks) just
  before and just after the `{"Land": "run"}` orchestration step, in the
  kernel's state layout (`LandModel.state`), stacked over time;
- what each Land's `push_distributed` calls offered and got back during
  `Land.run`: per ImperviousSurface the Sewer push, per Land the percolation
  and runoff pushes (zero where a push was not made);
- every garden irrigation-demand check (`push_check_handler[("Demand",
  "Garden")]`), with the garden's state at the time of the call.

The kernel can then run every step from Python's state with Python's
replies, and be compared against Python's result.

`cached_trace` stores a trace in `tests/compiled/golden/local/` (untracked),
keyed on the WSIMOD source, this file and a caller-supplied key, so a slow
Python run is only repeated when something it depends on changes.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

from wsimod.compiled.land import GROUPS, LAND_TANKS, POOLS, LandModel

CACHE_DIR = Path(__file__).resolve().parent / "golden" / "local"
GROUP_KEYS = tuple(k for k, _ in GROUPS)
EXTERNALS = ("sewer_reply", "percolation_reply", "runoff_reply")
OFFERS = ("sewer_offer", "percolation_offer", "runoff_offer")
GARDEN_FIELDS = ("storage", "evaporation", "precipitation")


@dataclass
class LandTrace:
    before: Dict  # state pytree, each leaf with a leading time axis
    after: Dict
    calls: Dict[str, np.ndarray]  # EXTERNALS + OFFERS: (T, n, L); runoff_offered
    garden: Dict[str, np.ndarray]  # t, j, storage, evaporation, precipitation, demand

    @property
    def n_steps(self):
        return self.calls["runoff_offered"].shape[0]

    def externals(self, t=slice(None)):
        return {k: self.calls[k][t] for k in EXTERNALS}

    def state(self, which, t):
        return _tree_map(lambda x: x[t], getattr(self, which))


# ----------------------------------------------------------------------------
# Reading Python state in the kernel's layout
# ----------------------------------------------------------------------------


class LandReader:
    """Reads every Land's state from live WSIMOD objects into the layout of
    `LandModel.state` (NumPy arrays), much faster than `capture`."""

    def __init__(self, model, lm: LandModel):
        self.names = lm.index.layout.names
        self.surfaces = {
            key: [model.nodes[p[1]].surfaces[p[3]] for p in paths]
            for key, paths in zip(GROUP_KEYS, lm.index.surfaces)
        }
        self.lands = [model.nodes[p[1]] for p in lm.index.lands]

    def vqips(self, dicts):
        names = self.names
        out = np.array([[d.get(n, 0.0) for n in names] for d in dicts], dtype=float)
        return out.reshape(len(dicts), len(names))

    def read(self):
        state = {}
        for key, objs in self.surfaces.items():
            gs = {"storage": self.vqips([s.storage for s in objs])}
            if key in ("growing", "garden"):
                gs["pools"] = np.array(
                    [
                        [
                            [
                                getattr(s.nutrient_pool, pool).storage[x]
                                for x in ("N", "P")
                            ]
                            for pool in POOLS
                        ]
                        for s in objs
                    ],
                    dtype=float,
                ).reshape(len(objs), len(POOLS), 2)
                gs["days_after_sow"] = np.array(
                    [
                        -1.0 if s.days_after_sow is None else float(s.days_after_sow)
                        for s in objs
                    ]
                )
                gs["crop_cover"] = np.array([float(s.crop_cover) for s in objs])
                gs["ground_cover"] = np.array([float(s.ground_cover) for s in objs])
            if key == "garden":
                for name in ("evaporation", "precipitation"):
                    gs[name] = self.vqips([getattr(s, name) for s in objs])
            state[key] = gs
        tanks = self.vqips(
            [getattr(n, t).storage for n in self.lands for t in LAND_TANKS]
        )
        state["land"] = {
            "tanks": tanks.reshape(len(self.lands), len(LAND_TANKS), len(self.names))
        }
        return state


# ----------------------------------------------------------------------------
# Running and recording
# ----------------------------------------------------------------------------


def trace_land(model, lm: LandModel, dates) -> LandTrace:
    layout = lm.index.layout
    L = layout.size
    reader = LandReader(model, lm)
    lands = lm.index.lands
    n_land = len(lands)
    impervious = lm.index.surfaces[GROUP_KEYS.index("impervious")]
    gardens = lm.index.surfaces[GROUP_KEYS.index("garden")]
    land_of = {lp: i for i, lp in enumerate(lands)}
    imp_of = {i: [] for i in range(n_land)}  # impervious rows in surface order
    for j, p in enumerate(impervious):
        imp_of[land_of[p[:2]]].append(j)
    T = len(dates)
    rows = {
        "sewer": len(impervious),
        "percolation": n_land,
        "runoff": n_land,
    }
    calls = {
        f"{kind}_{what}": np.zeros((T, n, L))
        for kind, n in rows.items()
        for what in ("offer", "reply")
    }
    calls["runoff_offered"] = np.zeros((T, n_land), dtype=bool)
    befores: List[Dict] = []
    afters: List[Dict] = []
    garden_rows: List[tuple] = []
    made: Dict[int, list] = {}
    step = {"t": -1}

    def wrap_push(i, original):
        def push_distributed(vqip, of_type=None, tag="default"):
            offer = layout.to_array(vqip)
            reply = original(vqip, of_type=of_type, tag=tag)
            made[i].append((tuple(of_type or ()), offer, layout.to_array(reply)))
            return reply

        return push_distributed

    def wrap_check(j, surface, original):
        def check(vqip=None):
            reply = original(vqip)
            garden_rows.append(
                (step["t"], j)
                + tuple(layout.to_array(getattr(surface, a)) for a in GARDEN_FIELDS)
                + (float(reply["volume"]),)
            )
            return reply

        return check

    patched = []
    for i, lp in enumerate(lands):
        node = model.nodes[lp[1]]
        node.push_distributed = wrap_push(i, node.push_distributed)
        patched.append(node)
    key = ("Demand", "Garden")
    for j, gp in enumerate(gardens):
        node = model.nodes[gp[1]]
        surface = node.surfaces[gp[3]]
        node.push_check_handler[key] = wrap_check(
            j, surface, node.push_check_handler[key]
        )

    try:
        for t, date in enumerate(dates):
            step["t"] = t
            for node in model.nodelist:
                node.t = date
                node.monthyear = date.to_period("M")
            for item in model.orchestration:
                for node_type, function in item.items():
                    is_land_run = (node_type, function) == ("Land", "run")
                    if is_land_run:
                        for i in range(n_land):
                            made[i] = []
                        befores.append(reader.read())
                    for node in model.nodes_type.get(node_type, {}).values():
                        getattr(node, function)()
                    if is_land_run:
                        afters.append(reader.read())
                        _split_calls(calls, t, made, imp_of)
            for name in model.river_discharge_order:
                model.nodes[name].distribute()
            for node in model.nodes.values():
                node.end_timestep()
            for arc in model.arcs.values():
                arc.end_timestep()
    finally:
        for node in patched:
            del node.push_distributed

    garden = {
        "t": np.array([r[0] for r in garden_rows], dtype=int),
        "j": np.array([r[1] for r in garden_rows], dtype=int),
        "demand": np.array([r[5] for r in garden_rows], dtype=float),
    }
    for k, name in enumerate(GARDEN_FIELDS):
        garden[name] = np.array([r[2 + k] for r in garden_rows]).reshape(-1, L)
    return LandTrace(_stack(befores), _stack(afters), calls, garden)


def _split_calls(calls, t, made, imp_of):
    for i, entries in made.items():
        by = {
            kind: [(o, r) for of_type, o, r in entries if of_type == types]
            for kind, types in (
                ("sewer", ("Sewer",)),
                ("percolation", ("Groundwater",)),
                ("runoff", ("River", "Node")),
            )
        }
        assert len(by["sewer"]) == len(imp_of[i]), (i, entries)
        assert len(by["percolation"]) == 1 and len(by["runoff"]) <= 1, (i, entries)
        assert len(entries) == sum(len(v) for v in by.values()), (i, entries)
        rows = {"sewer": imp_of[i], "percolation": [i], "runoff": [i]}
        for kind, pairs in by.items():
            for row, (o, r) in zip(rows[kind], pairs):
                calls[f"{kind}_offer"][t, row] = o
                calls[f"{kind}_reply"][t, row] = r
        calls["runoff_offered"][t, i] = bool(by["runoff"])


# ----------------------------------------------------------------------------
# Pytree helpers and the on-disk cache
# ----------------------------------------------------------------------------


def _tree_map(f, tree):
    if isinstance(tree, dict):
        return {k: _tree_map(f, v) for k, v in tree.items()}
    return f(tree)


def _stack(trees):
    first = trees[0]
    if isinstance(first, dict):
        return {k: _stack([t[k] for t in trees]) for k in first}
    return np.stack(trees)


def _flatten(tree, prefix, out):
    for k, v in tree.items():
        if isinstance(v, dict):
            _flatten(v, f"{prefix}{k}/", out)
        else:
            out[f"{prefix}{k}"] = np.asarray(v)
    return out


def _unflatten(flat, prefix):
    out = {}
    for name, v in flat.items():
        if not name.startswith(prefix):
            continue
        parts = name[len(prefix) :].split("/")
        d = out
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return out


def save_trace(trace: LandTrace, path: Path, signature: str):
    flat = {"signature": np.array(signature)}
    _flatten(trace.before, "before/", flat)
    _flatten(trace.after, "after/", flat)
    _flatten(trace.calls, "calls/", flat)
    _flatten(trace.garden, "garden/", flat)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **flat)
    tmp.replace(path)


def load_trace(path: Path, signature: str):
    """The trace at `path`, or None if missing or recorded for another setup."""
    if not path.exists():
        return None
    with np.load(path) as data:
        if str(data["signature"]) != signature:
            return None
        flat = {k: data[k] for k in data.files}
    return LandTrace(
        _unflatten(flat, "before/"),
        _unflatten(flat, "after/"),
        _unflatten(flat, "calls/"),
        _unflatten(flat, "garden/"),
    )


def source_digest():
    """Hash of the WSIMOD source a Python run depends on, and of this file.

    The compiled package is excluded (it doesn't change the Python run); the
    structure the trace is laid out in is in the signature instead.
    """
    root = Path(__file__).resolve().parents[2] / "wsimod"
    h = hashlib.sha256()
    files = sorted(p for p in root.rglob("*.py") if "compiled" not in p.parts)
    for p in files + [Path(__file__).resolve()]:
        h.update(str(p.relative_to(p.parents[1])).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def signature(lm: LandModel, dates, key: str):
    """What a trace depends on: source, caller key, dates and kernel layout."""
    h = hashlib.sha256()
    for part in (
        source_digest(),
        key,
        repr([str(d) for d in dates]),
        repr(lm.index.layout.names),
        repr(lm.index.lands),
        repr(lm.index.surfaces),
    ):
        h.update(part.encode())
        h.update(b"\0")
    return h.hexdigest()


def cached_trace(
    name: str, model, lm: LandModel, dates, key: str, record: Callable = trace_land
):
    """Load the trace `name` from the cache, or record and store it."""
    path = CACHE_DIR / f"land_trace_{name}.npz"
    sig = signature(lm, dates, key)
    trace = load_trace(path, sig)
    if trace is None:
        trace = record(model, lm, dates)
        save_trace(trace, path, sig)
    return trace
