"""Frontend: read a WSIMOD model into the static structure, forcing, state
and parameters that the compiled backend runs on.

`analyse(model, dates)` returns a `Frontend`:

- `structure` (`Structure`): everything fixed by the model's structure: the
  VQIP layout, `FLOAT_ACCURACY`, node and arc names with index maps, arc
  endpoints, each node's arc order, objects grouped by exact class, the
  per-timestep schedule (from `model.orchestration` and `model.nodes_type`),
  a deterministic river discharge order, and each surface's function lists.
- `forcing` (`Forcing`): input time series for the simulated dates: daily
  node data and monthly surface data, as arrays.
- `state`, `params`: captured values and metadata (see capture.py).

Before any of that, `analyse` checks that the model only uses behaviour the
compiled backend reproduces, and raises one `CompileError` listing every
problem: unsupported classes, unsupported orchestration steps, methods
replaced by monkeypatching or WSIMOD extensions, unexpected surface function
lists, decay (not in the first version), and a VQIP layout that differs from
the model's pollutants.

`write_back(model, frontend, state=..., params=...)` writes values into a
model built the same way (capture.restore).
"""

import inspect
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from wsimod.core import constants
from wsimod.nodes.demand import ResidentialDemand
from wsimod.nodes.land import (
    GardenSurface,
    GrowingSurface,
    ImperviousSurface,
    Land,
    PerviousSurface,
)
from wsimod.nodes.sewer import Sewer
from wsimod.nodes.storage import Groundwater, Reservoir, River
from wsimod.nodes.wtw import FWTW, WWTW

from . import capture, registry
from .capture import Meta, Path
from .layout import VQIPLayout


class CompileError(ValueError):
    """The model uses behaviour the compiled backend doesn't reproduce."""

    def __init__(self, problems: List[str]):
        self.problems = list(problems)
        lines = "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(f"cannot compile this model:\n{lines}")


# Orchestration steps the backend implements: (exact class, method name).
# River distribution is not here: it runs in river_order after the schedule.
SUPPORTED_STEPS = {
    (FWTW, "treat_water"),
    (ResidentialDemand, "create_demand"),
    (Land, "run"),
    (Land, "apply_irrigation"),
    (Groundwater, "infiltrate"),
    (Groundwater, "distribute"),
    (Sewer, "make_discharge"),
    (WWTW, "calculate_discharge"),
    (WWTW, "make_discharge"),
    (River, "calculate_discharge"),
    (Reservoir, "make_abstractions"),
}

HANDLER_TABLES = (
    "pull_set_handler",
    "pull_check_handler",
    "push_set_handler",
    "push_check_handler",
)

# Node classes WSIMOD treats as river network nodes when ordering rivers
# (Model.add_arcs / add_instantiated_arcs compare class names).
RIVER_NETWORK = ("River", "Node", "Waste", "Reservoir")


# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    """One orchestration entry: call `function` on these nodes, in order."""

    type_key: str  # key in model.nodes_type (e.g. "Demand", "Foul")
    function: str
    nodes: Tuple[int, ...]  # node indices, in nodes_type insertion order


@dataclass(frozen=True)
class Structure:
    layout: VQIPLayout
    float_accuracy: float
    nodes: Tuple[str, ...]
    node_index: Mapping[str, int]
    node_class: Tuple[type, ...]
    arcs: Tuple[str, ...]
    arc_index: Mapping[str, int]
    arc_class: Tuple[type, ...]
    arc_in: np.ndarray  # node index of each arc's in_port
    arc_out: np.ndarray  # node index of each arc's out_port
    node_in_arcs: Tuple[Tuple[int, ...], ...]  # per node, in WSIMOD's order
    node_out_arcs: Tuple[Tuple[int, ...], ...]
    groups: Mapping[type, Tuple[Path, ...]]  # objects by exact class
    object_index: Mapping[Path, Tuple[type, int]]  # path -> (class, index)
    schedule: Tuple[Step, ...]
    river_order: Tuple[int, ...]  # node indices
    surfaces: Tuple[Tuple[str, str, Path], ...]  # (land node, surface, path)
    surface_functions: Mapping[Path, Tuple[Tuple[str, ...], ...]]
    # Per node, each handler table as {tag: function qualname}. The patch
    # check guarantees these are WSIMOD's own functions; the kernels check
    # they are the ones they implement.
    handlers: Mapping[str, Mapping[str, Mapping[Any, str]]]
    # Per object, its structural settings with plain values (numbers,
    # strings, bools), e.g. a surface's adsorption_nr_maxiter loop bound.
    settings: Mapping[Path, Mapping[str, Any]]


@dataclass
class Forcing:
    dates: pd.DatetimeIndex
    months: Tuple[pd.Period, ...]
    month_index: np.ndarray  # (T,) index into months for each date
    daily: Dict[Tuple[Path, str], np.ndarray] = field(default_factory=dict)
    monthly: Dict[Tuple[Path, str], np.ndarray] = field(default_factory=dict)
    # (object path, variable) -> number of dates (or months) with no value.
    # Missing values are NaN; WSIMOD would only fail if it read them.
    missing: Dict[Tuple[Path, str], int] = field(default_factory=dict)


@dataclass
class Frontend:
    structure: Structure
    forcing: Forcing
    state: Tuple[Dict[Path, np.ndarray], Dict[Path, Meta]]
    params: Tuple[Dict[Path, np.ndarray], Dict[Path, Meta]]


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------


def _is_wsimod_function(f) -> bool:
    module = getattr(f, "__module__", "") or ""
    return module.startswith("wsimod.") and not module.startswith("wsimod.compiled")


def _callable_problem(value) -> Optional[str]:
    """Why a callable attribute isn't WSIMOD's own code, or None if it is."""
    if inspect.ismethod(value):
        f = value.__func__
        owner = type(value.__self__)
        genuine = inspect.getattr_static(owner, f.__name__, None)
        if genuine is not f or not _is_wsimod_function(f):
            return f"method {f.__qualname__} from {f.__module__}"
        return None
    if inspect.isfunction(value):
        if not _is_wsimod_function(value):
            return f"function {value.__qualname__} from {value.__module__}"
        return None
    if callable(value) and not isinstance(value, type):
        return f"callable {type(value).__name__}"
    return None


def _containers(value):
    """Callables held directly or one level down in a list/tuple/dict."""
    if isinstance(value, dict):
        return list(value.items())
    if isinstance(value, (list, tuple)):
        return list(enumerate(value))
    return [(None, value)]


def find_patches(objects) -> List[str]:
    """Methods that aren't WSIMOD's own: monkeypatches, extensions, lambdas
    from user code, in object attributes, handler tables and function lists,
    and in the methods of the supported classes themselves."""
    problems = []
    for path, obj in objects:
        where = "/".join(map(str, path))
        for attr, value in vars(obj).items():
            if attr.startswith("_patched_"):
                problems.append(f"{where}: patched by a WSIMOD extension ({attr})")
            for key, item in _containers(value):
                why = _callable_problem(item)
                if why:
                    at = attr if key is None else f"{attr}[{key!r}]"
                    problems.append(f"{where}.{at}: {why}")
    for cls in registry.REGISTRY:
        for klass in cls.__mro__[:-1]:
            for name, f in vars(klass).items():
                if inspect.isfunction(f) and not _is_wsimod_function(f):
                    problems.append(
                        f"class {klass.__name__}.{name} replaced by "
                        f"{f.__qualname__} from {f.__module__}"
                    )
    return sorted(set(problems))


def expected_surface_functions(surface) -> Tuple[Tuple[str, ...], ...]:
    """(inflows, processes, outflows) names WSIMOD's constructors would set.

    Mirrors Surface, ImperviousSurface, PerviousSurface and GrowingSurface
    __init__ (land.py 375-382, 619-621, 830-841, 1275-1291).
    """
    data_vars = {k[0] for k in (surface.data_input_dict or {})}
    inflows = []
    if "nhx-dry" in data_vars:
        inflows += ["atmospheric_deposition", "precipitation_deposition"]
    if len(surface.pollutant_load) > 0:
        inflows.append("simple_deposition")
    processes, outflows = [], []
    if type(surface) is ImperviousSurface:
        inflows.append("precipitation_evaporation")
        outflows.append("push_to_sewers")
    if isinstance(surface, PerviousSurface):
        inflows.append("ihacres")
        processes.append("calculate_soil_temperature")
        outflows.append("route")
    if type(surface) in (GrowingSurface, GardenSurface):
        inflows.insert(0, "calc_crop_cover")
        if "nitrate" in constants.POLLUTANTS:
            inflows += ["effective_precipitation_flushing", "fertiliser", "manure"]
            processes += [
                "calc_temperature_dependence_factor",
                "calc_soil_moisture_dependence_factor",
                "soil_pool_transformation",
                "calc_crop_uptake",
                "erosion",
                "denitrification",
                "adsorption",
            ]
    return tuple(inflows), tuple(processes), tuple(outflows)


def surface_functions(surface) -> Tuple[Tuple[str, ...], ...]:
    return tuple(
        tuple(f.__name__ for f in getattr(surface, attr))
        for attr in ("inflows", "processes", "outflows")
    )


def _layout_problems(layout: VQIPLayout) -> List[str]:
    expected = VQIPLayout.from_constants()
    if set(layout.additive) != set(expected.additive) or set(
        layout.non_additive
    ) != set(expected.non_additive):
        return [
            "VQIP layout must contain the model's pollutants "
            f"(additive {expected.additive}, non-additive {expected.non_additive}); "
            f"got additive {layout.additive}, non-additive {layout.non_additive}"
        ]
    return []


# ----------------------------------------------------------------------------
# River order
# ----------------------------------------------------------------------------


def river_upstreamness(model) -> Dict[str, int]:
    """WSIMOD's upstreamness levels (Model.assign_upstream), without sets.

    Levels are deterministic in WSIMOD; only the order of rivers within a
    level depends on the hash seed (docs/design/wsimod-bugs.md #4).
    """
    arcs = [
        a
        for a in model.arcs.values()
        if type(a.in_port).__name__ in RIVER_NETWORK
        and type(a.out_port).__name__ in RIVER_NETWORK
    ]
    if not arcs or "Waste" not in model.nodes_type:
        return {}
    level = {name: 0 for name in model.nodes_type["Waste"]}
    while True:
        found = {
            a.in_port.name
            for a in arcs
            if a.out_port.name in level and a.in_port.name not in level
        }
        if not found:
            return level
        ind = max(level.values()) + 1
        for name in found:
            level[name] = ind


def deterministic_river_order(model) -> List[str]:
    """Rivers by decreasing upstreamness, ties broken by name.

    If the model's own order isn't a WSIMOD upstreamness order (set by hand),
    it is kept as given.
    """
    current = list(model.river_discharge_order)
    level = river_upstreamness(model)
    if not all(name in level for name in current):
        return current
    levels = [level[n] for n in current]
    if levels != sorted(levels, reverse=True):
        return current
    return sorted(current, key=lambda n: (-level[n], n))


# ----------------------------------------------------------------------------
# Forcing
# ----------------------------------------------------------------------------


def extract_forcing(objects, dates) -> Forcing:
    dates = pd.DatetimeIndex(dates)
    periods = dates.to_period("M")
    months = tuple(pd.unique(periods))
    month_pos = {m: i for i, m in enumerate(months)}
    forcing = Forcing(
        dates=dates,
        months=months,
        month_index=np.array([month_pos[p] for p in periods], dtype=np.int64),
    )
    date_keys = list(dates)
    cache: Dict[Tuple[int, str, bool], Tuple[np.ndarray, int]] = {}
    for path, obj in objects:
        for attr in registry.spec_for(obj).data:
            data = getattr(obj, attr)
            if not data:
                continue
            monthly = isinstance(next(iter(data))[1], pd.Period)
            keys = months if monthly else date_keys
            for var in sorted({k[0] for k in data}):
                cached = cache.get((id(data), var, monthly))
                if cached is None:
                    values = np.array(
                        [data.get((var, k), np.nan) for k in keys], dtype=float
                    )
                    cached = cache[(id(data), var, monthly)] = (
                        values,
                        int(np.isnan(values).sum()),
                    )
                values, n_missing = cached
                (forcing.monthly if monthly else forcing.daily)[(path, var)] = values
                if n_missing:
                    forcing.missing[(path, var)] = n_missing
    return forcing


# ----------------------------------------------------------------------------
# Analyse
# ----------------------------------------------------------------------------


def analyse(model, dates=None, layout: Optional[VQIPLayout] = None) -> Frontend:
    """Check a model and read its structure, forcing, state and parameters."""
    layout = layout if layout is not None else VQIPLayout.from_constants()
    dates = list(model.dates if dates is None else dates)
    problems = _layout_problems(layout)

    try:
        objects = list(capture.walk(model))
    except capture.UnsupportedError as e:
        raise CompileError([str(e)]) from e

    problems += find_patches(objects)
    if getattr(model, "extensions", None):
        problems.append(f"WSIMOD extensions are not supported: {model.extensions}")

    # Nodes and arcs
    nodes = tuple(model.nodes)
    node_index = {n: i for i, n in enumerate(nodes)}
    arcs = tuple(model.arcs)
    arc_index = {a: i for i, a in enumerate(arcs)}
    arc_objs = [model.arcs[a] for a in arcs]
    port_problems = [
        f"arc {a.name}: port {port.name} is not a model node"
        for a in arc_objs
        for port in (a.in_port, a.out_port)
        if model.nodes.get(port.name) is not port
    ]
    if port_problems:  # the index maps below need valid ports
        raise CompileError(problems + port_problems)
    node_in_arcs = tuple(
        tuple(arc_index[a] for a in model.nodes[n].in_arcs) for n in nodes
    )
    node_out_arcs = tuple(
        tuple(arc_index[a] for a in model.nodes[n].out_arcs) for n in nodes
    )

    # Schedule
    schedule = []
    for entry in model.orchestration:
        for key, function in entry.items():
            members = list(model.nodes_type.get(key, {}).values())
            if not members:
                continue
            for node in members:
                if (type(node), function) not in SUPPORTED_STEPS:
                    problems.append(
                        f"orchestration step {key}.{function} on node {node.name} "
                        f"({type(node).__name__}) is not supported"
                    )
            schedule.append(
                Step(key, function, tuple(node_index[n.name] for n in members))
            )
    for name in model.river_discharge_order:
        if type(model.nodes[name]) is not River:
            problems.append(f"river_discharge_order contains non-River {name}")
    river_order = tuple(node_index[n] for n in deterministic_river_order(model))

    # Objects by class; surfaces and their function lists
    groups: Dict[type, List[Path]] = {}
    for path, obj in objects:
        groups.setdefault(type(obj), []).append(path)
    object_index = {
        p: (cls, i) for cls, paths in groups.items() for i, p in enumerate(paths)
    }
    surfaces, functions = [], {}
    for path, obj in objects:
        if type(obj) is Land:
            if len(obj.irrigation_functions) != 1:
                problems.append(f"{obj.name}: IrrigationSurfaces are not supported")
            for i, s in enumerate(obj.surfaces):
                spath = (*path, "surfaces", i)
                surfaces.append((obj.name, s.surface, spath))
                got, want = surface_functions(s), expected_surface_functions(s)
                if got != want:
                    problems.append(
                        f"{obj.name}/{s.surface}: function lists {got} differ from "
                        f"WSIMOD's {want}"
                    )
                functions[spath] = got
        spec = registry.spec_for(obj)
        if "decays" in spec.params and getattr(obj, "decays"):
            problems.append(f"{'/'.join(map(str, path))}: decay is not supported yet")
        if "decays" in spec.structural and getattr(obj, "decays", None):
            problems.append(f"{'/'.join(map(str, path))}: decay is not supported yet")
    if problems:
        raise CompileError(problems)

    structure = Structure(
        layout=layout,
        float_accuracy=float(constants.FLOAT_ACCURACY),
        nodes=nodes,
        node_index=node_index,
        node_class=tuple(type(model.nodes[n]) for n in nodes),
        arcs=arcs,
        arc_index=arc_index,
        arc_class=tuple(type(a) for a in arc_objs),
        arc_in=np.array([node_index[a.in_port.name] for a in arc_objs], dtype=int),
        arc_out=np.array([node_index[a.out_port.name] for a in arc_objs], dtype=int),
        node_in_arcs=node_in_arcs,
        node_out_arcs=node_out_arcs,
        groups={cls: tuple(paths) for cls, paths in groups.items()},
        object_index=object_index,
        schedule=tuple(schedule),
        river_order=river_order,
        surfaces=tuple(surfaces),
        surface_functions=functions,
        handlers={
            n: {
                table: {
                    tag: getattr(f, "__qualname__", repr(f))
                    for tag, f in getattr(model.nodes[n], table).items()
                }
                for table in HANDLER_TABLES
            }
            for n in nodes
        },
        settings={
            path: {
                a: getattr(obj, a)
                for a in registry.spec_for(obj).structural
                if isinstance(getattr(obj, a, None), (int, float, bool, str))
            }
            for path, obj in objects
        },
    )
    return Frontend(
        structure=structure,
        forcing=extract_forcing(objects, dates),
        state=capture.capture(model, layout, "state"),
        params=capture.capture(model, layout, "params"),
    )


def write_back(
    model,
    frontend: Frontend,
    state: Optional[Mapping[Path, Any]] = None,
    params: Optional[Mapping[Path, Any]] = None,
) -> None:
    """Write state and/or parameter values into a model built the same way.

    Values default to the ones captured by `analyse`. Parameters are written
    first, so derived values and mirrors are recomputed before state.
    """
    layout = frontend.structure.layout
    if params is not None:
        capture.restore(model, dict(params), frontend.params[1], layout)
    if state is not None:
        capture.restore(model, dict(state), frontend.state[1], layout)
