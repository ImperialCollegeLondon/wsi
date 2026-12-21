"""Compiled records as `Model.run`'s tables.

`OutputIndex` is built at compile time from the WSIMOD model. It holds the
order in which `Model.run` writes its rows and columns. `to_wsimod` turns
the records of `CompiledModel.simulate_fn` into the `flows`, `tanks` and
`surfaces` DataFrames that `Model.run` returns, with the same rows in the same
order and the same columns, so analysis code written for WSIMOD works
unchanged.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from wsimod.core import constants as C
from wsimod.nodes.land import ImperviousSurface
from wsimod.nodes.tanks import QueueTank, ResidenceTank, Tank

from . import land as ld
from .frontend import CompileError

# Which record holds each kind of tank: (record key, how to find the row).
_TANK_SOURCE = {
    ("Groundwater", "tank"): "storage",
    ("Reservoir", "tank"): "storage",
    ("River", "tank"): "river",
    ("Sewer", "sewer_tank"): "sewer",
    ("WWTW", "stormwater_tank"): "wwtw",
    ("FWTW", "service_reservoir_tank"): "fwtw",
}
_LAND_TANKS = {name: k for k, name in enumerate(ld.LAND_TANKS)}

PERVIOUS_FIELDS = (
    "percolation",
    "subsurface_r",
    "surface_r",
    "storage",
    "evaporation",
    "precipitation",
    "tank_recharge",
    "capacity",
    "time",
    "et0_coef",
)
IMPERVIOUS_FIELDS = ("storage", "evaporation", "precipitation", "capacity", "time")


@dataclass
class OutputIndex:
    arcs: Tuple[str, ...]
    pollutants: Tuple[str, ...]  # WSIMOD's column order (constants.POLLUTANTS)
    tanks: Tuple[Tuple[str, str, str, tuple], ...]  # (node, prop, record, row)
    node_tank: Dict[str, Tuple[str, tuple]]  # node -> its `tank`'s (record, row)
    surfaces: Dict[Tuple[str, str], Tuple[str, int, bool]]  # -> (group, row, imp)
    lands: Tuple[Tuple[str, Tuple[str, ...]], ...]  # (Land, its surfaces), in
    # nodes_type["Land"] order

    @classmethod
    def build(cls, cm, model):
        s = cm.fe.structure
        node_type = cm.net.node_type
        tanks, node_tank = [], {}
        for name, node in model.nodes.items():
            i = s.node_index[name]
            kind = node_type[i]
            for prop in dir(node):
                value = getattr(node, prop)
                if value.__class__ not in (QueueTank, Tank, ResidenceTank):
                    continue
                if kind == "Land" and prop in _LAND_TANKS:
                    src = ("land", (int(cm.land_row[i]), _LAND_TANKS[prop]))
                elif (kind, prop) in _TANK_SOURCE:
                    group = _TANK_SOURCE[(kind, prop)]
                    net_group = "storage" if group == "storage" else group
                    src = (group, (int(cm.net.local[net_group][i]),))
                else:
                    raise CompileError([f"{name}.{prop}: tank not recorded"])
                tanks.append((name, prop, *src))
                if prop == "tank":
                    node_tank[name] = src
        surfaces = {}
        for (key, _), paths in zip(ld.GROUPS, cm.land.index.surfaces):
            for row, p in enumerate(paths):
                obj = model.nodes[p[1]].surfaces[p[3]]
                if (p[1], obj.surface) in surfaces:
                    raise CompileError([f"{p[1]}: two surfaces named {obj.surface}"])
                surfaces[(p[1], obj.surface)] = (
                    key,
                    row,
                    isinstance(obj, ImperviousSurface),
                )
        missing = set(cm.layout.pollutants) ^ set(C.POLLUTANTS)
        if missing:
            raise CompileError([f"pollutants differ from constants: {missing}"])
        return cls(
            arcs=tuple(s.arcs),
            pollutants=tuple(C.POLLUTANTS),
            tanks=tuple(tanks),
            node_tank=node_tank,
            surfaces=surfaces,
            lands=tuple(
                (name, tuple(x.surface for x in node.surfaces))
                for name, node in model.nodes_type.get("Land", {}).items()
            ),
        )


def _frame(slots: List[Tuple[Dict[str, object], Sequence[str]]], T: int):
    """Rows t * n + j for each timestep t and slot j; each slot is (values,
    keys in WSIMOD's dict order). Columns: keys in first-seen order."""
    n = len(slots)
    columns: List[str] = []
    for _, keys in slots:
        for k in keys:
            if k not in columns:
                columns.append(k)
    data = {}
    for col in columns:
        parts = []
        for values, keys in slots:
            if col in keys:
                v = values[col]
                parts.append(
                    np.broadcast_to(
                        np.asarray(v, dtype=object if isinstance(v, str) else None),
                        (T,),
                    )
                )
            else:
                parts.append(np.full(T, np.nan))
        data[col] = np.stack(parts, axis=1).reshape(T * n) if n else np.array([])
    return pd.DataFrame(data, columns=columns)


def to_wsimod(
    cm,
    records,
    params=None,
    dates=None,
    record_tanks: Optional[Sequence[str]] = None,
    record_surfaces: Optional[Sequence[Tuple[str, str]]] = None,
    record_all: bool = True,
):
    """(flows, tanks, surfaces) DataFrames, as `Model.run(dates, record_arcs,
    record_tanks, record_surfaces, record_all)` returns them (with
    `record_arcs` = all arcs when `record_all`)."""
    out: OutputIndex = cm.outputs
    params = cm.params if params is None else params
    dates = pd.DatetimeIndex(cm.dates if dates is None else dates)
    T = len(dates)
    L = cm.layout
    pol_idx = [L.index(p) for p in out.pollutants]
    time = dates.to_numpy()

    def vqip_cols(arr):  # (T, L) -> {volume key handled by caller, pols}
        return {p: arr[:, i] for p, i in zip(out.pollutants, pol_idx)}

    # Flows: every arc, every timestep.
    flows_rec = np.asarray(records["flows"])
    slots = []
    if record_all:
        for a, name in enumerate(out.arcs):
            v = flows_rec[:, a]
            slots.append(
                (
                    {"arc": name, "flow": v[:, 0], "time": time, **vqip_cols(v)},
                    ("arc", "flow", "time") + out.pollutants,
                )
            )
    flows = _frame(slots, T)

    # Tanks: the requested nodes' `tank`, then (record_all) every tank.
    tank_rec = {k: np.asarray(v) for k, v in records["tanks"].items()}

    def tank_values(group, row):
        return tank_rec[group][(slice(None),) + tuple(row)]

    slots = []
    for name in record_tanks or []:
        v = tank_values(*out.node_tank[name])
        slots.append(
            (
                {"node": name, "storage": v[:, 0], "time": time},
                ("node", "storage", "time"),
            )
        )
    if record_all:
        for name, prop, group, row in out.tanks:
            v = tank_values(group, row)
            slots.append(
                (
                    {
                        "node": name,
                        "time": time,
                        "storage": v[:, 0],
                        "prop": prop,
                        **vqip_cols(v),
                    },
                    ("node", "time", "storage", "prop") + out.pollutants,
                )
            )
    tanks = _frame(slots, T)

    # Surfaces: the requested ones, then (record_all) every Land's.
    surf_rec = {
        k: {f: np.asarray(v) for f, v in g.items()}
        for k, g in records["surfaces"].items()
    }
    capacity = {
        key: np.asarray(ld.derived(klass, params["land"][key])["capacity"])
        for key, klass in ld.GROUPS
        if key in params["land"]
    }

    def surface_slot(node, surface):
        key, row, imp = out.surfaces[(node, surface)]
        g = surf_rec[key]
        S = g["storage"][:, row]
        values = {
            "node": node,
            "surface": surface,
            "storage": S[:, 0],
            "evaporation": g["evaporation"][:, row],
            "precipitation": g["precipitation"][:, row],
            "capacity": capacity[key][row],
            "time": time,
            **vqip_cols(S),
        }
        if imp:
            return values, ("node", "surface") + IMPERVIOUS_FIELDS + out.pollutants
        for f in (
            "percolation",
            "subsurface_r",
            "surface_r",
            "tank_recharge",
            "et0_coef",
        ):
            values[f] = g[f][:, row]
        return values, ("node", "surface") + PERVIOUS_FIELDS + out.pollutants

    slots = [surface_slot(n, s) for n, s in record_surfaces or []]
    if record_all:
        for land, names in out.lands:
            slots += [surface_slot(land, s) for s in names]
    surfaces = _frame(slots, T)
    return flows, tanks, surfaces
