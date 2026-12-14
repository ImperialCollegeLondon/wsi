"""Attribute specs for every supported WSIMOD class (see registry.py).

Conventions used throughout:

- `storage_` (lagged storage) and similar `*_` copies exist only for WSIMOD's
  per-timestep mass-balance check, so they are trackers.
- `initial_storage` is only read when an object is constructed. The current
  storage is captured as state instead, so it is structural.
- Integer settings that shape arrays (queue lengths) are structural: changing
  them changes the compiled program, not a parameter value.
- Parameters are the values a user sets, matching `apply_overrides`. Values
  WSIMOD computes from them are `derived`, with formulas written to match
  WSIMOD's own arithmetic (tests/compiled/test_derived.py checks each one
  against `apply_overrides`).
- A node's copy of its tank's parameter (Storage.capacity, Sewer.chamber_area,
  WWTW.stormwater_storage_capacity, Land.surface_residence_time) is a
  `mirror`: the tank's value is the parameter.
"""

from wsimod.arcs.arcs import AltQueueArc, Arc
from wsimod.core import constants
from wsimod.nodes.demand import ResidentialDemand
from wsimod.nodes.distribution import UnlimitedDistribution
from wsimod.nodes.land import (
    GardenSurface,
    GrowingSurface,
    ImperviousSurface,
    Land,
    PerviousSurface,
)
from wsimod.nodes.nodes import Node
from wsimod.nodes.nutrient_pool import NutrientPool, NutrientStore
from wsimod.nodes.sewer import Sewer
from wsimod.nodes.storage import Groundwater, Reservoir, River
from wsimod.nodes.tanks import QueueTank, ResidenceTank, Tank
from wsimod.nodes.waste import Waste
from wsimod.nodes.wtw import FWTW, WWTW

from .registry import (
    FLOAT,
    FLOAT_LIST,
    NESTED_DICT,
    NUTRIENT,
    OPTIONAL_COUNT,
    POLLUTANT_DICT,
    QUEUE,
    TIMEAREA,
    VQIP,
    Spec,
    register,
)

# ----------------------------------------------------------------------------
# Shared pieces
# ----------------------------------------------------------------------------

WSIOBJ = Spec(structural=("empty_vqip_predefined",))

MASS_BALANCE = ("mass_balance_in", "mass_balance_out", "mass_balance_ds")

NODE = WSIOBJ.extend(
    data=("data_input_dict",),
    structural=(
        "name",
        "t",
        "monthyear",
        "in_arcs",
        "out_arcs",
        "in_arcs_type",
        "out_arcs_type",
        "pull_set_handler",
        "push_set_handler",
        "pull_check_handler",
        "push_check_handler",
    )
    + MASS_BALANCE,
)

# ----------------------------------------------------------------------------
# Tanks
# ----------------------------------------------------------------------------

TANK = WSIOBJ.extend(
    state={"storage": VQIP},
    params={"capacity": FLOAT, "area": FLOAT, "datum": FLOAT},
    trackers=("storage_",),
    structural=("initial_storage",),
)
register(Tank, TANK)

register(ResidenceTank, TANK.extend(params={"residence_time": FLOAT}))

register(
    QueueTank,
    TANK.extend(
        # active_storage: water whose delay has elapsed (available to pull)
        state={"active_storage": VQIP},
        children=("internal_arc",),
        structural=("number_of_timesteps", "in_arcs", "out_arcs", "end_timestep"),
    ),
)

# ----------------------------------------------------------------------------
# Arcs
# ----------------------------------------------------------------------------

ARC = WSIOBJ.extend(
    params={"capacity": FLOAT, "preference": FLOAT},
    # Flows are reset every timestep; they are reported as outputs.
    trackers=("flow_in", "flow_out", "vqip_in", "vqip_out"),
    structural=("name", "in_port", "out_port") + MASS_BALANCE,
    metadata=True,  # extra config keys (e.g. wb_id) become attributes
)
register(Arc, ARC)

register(
    AltQueueArc,
    ARC.extend(
        # queue: {delay: VQIP} of water still in transit. max_travel is the
        # largest delay seen, which WSIMOD grows as new delays are used.
        state={"queue": QUEUE, "max_travel": FLOAT},
        trackers=("queue_storage", "queue_storage_"),
        structural=("number_of_timesteps", "queue_arc_sum"),
    ),
)

# ----------------------------------------------------------------------------
# Nodes
# ----------------------------------------------------------------------------

register(Node, NODE)
register(Waste, NODE)

TANK_MIRRORS = {"capacity": "tank.capacity", "area": "tank.area", "datum": "tank.datum"}

STORAGE_BASE = NODE.extend(
    children=("tank",),
    # decays is None in supported models (a dict would make tank a DecayTank).
    structural=("initial_storage", "decays"),
)
STORAGE = STORAGE_BASE.extend(mirrors=TANK_MIRRORS)
register(Reservoir, STORAGE)

register(
    Groundwater,
    STORAGE.extend(
        # Groundwater's tank is a plain Tank: residence_time is the node's own.
        params={
            "residence_time": FLOAT,
            "infiltration_threshold": FLOAT,
            "infiltration_pct": FLOAT,
        },
    ),
)

register(
    River,
    STORAGE_BASE.extend(
        mirrors={"datum": "tank.datum"},
        # River.apply_overrides: area is length * width and capacity is
        # always unbounded, on both the node and its tank.
        derived={
            "area": lambda p: p["length"] * p["width"],
            "tank.area": lambda p: p["area"],
            "capacity": lambda p: constants.UNBOUNDED_CAPACITY,
            "tank.capacity": lambda p: constants.UNBOUNDED_CAPACITY,
        },
        state={
            # Rolling lists appended by biochemical_processes (only when
            # nitrate is a pollutant); steady lengths max_*_lag + 1.
            "lagged_temperatures": FLOAT_LIST,
            "lagged_total_phosphorus": FLOAT_LIST,
            # Recomputed before every read, but never reset; kept as state so
            # write-back is exact.
            "current_depth": FLOAT,
        },
        params={
            "length": FLOAT,
            "width": FLOAT,
            "velocity": FLOAT,
            "damp": FLOAT,
            "mrf": FLOAT,
            "uptake_PNratio": FLOAT,
            "denpar_w": FLOAT,
            "T_wdays": FLOAT,
            "halfsatINwater": FLOAT,
            "hsatTP": FLOAT,
            "limpppar": FLOAT,
            "prodNpar": FLOAT,
            "prodPpar": FLOAT,
            "muptNpar": FLOAT,
            "muptPpar": FLOAT,
        },
        trackers=("bio_in", "bio_out"),
        unused=(
            "depth",  # only triggers a warning
            "bulk_density",
            "T_10_days",  # always [] after __init__
            "T_20_days",
            "TP_365_days",
        ),
        structural=(
            "max_temp_lag",  # buffer sizes (max_phosphorus_lag is also a divisor)
            "max_phosphorus_lag",
            "din_components",
            "end_timestep",  # bound method River.end_timestep_
        ),
    ),
)

register(
    Sewer,
    NODE.extend(
        params={"pipe_timearea": TIMEAREA},
        mirrors={
            "capacity": "sewer_tank.capacity",
            "chamber_area": "sewer_tank.area",
            "chamber_floor": "sewer_tank.datum",
        },
        children=("sewer_tank",),
        # Integer delay: selects the queue slot (shapes the queue).
        structural=("pipe_time",),
    ),
)

register(
    UnlimitedDistribution,
    NODE.extend(
        trackers=("supplied",),
        # UnlimitedDistribution replaces the leakage-decorated handlers that
        # Distribution installs, so leakage has no effect.
        unused=("leakage",),
    ),
)

# Water treatment works. The node-level *_storage_* settings mirror the
# child tank's capacity/area/datum.
WTW = NODE.extend(
    # liquor is never reset: the next step blends into it and re-adds it.
    state={"liquor": VQIP},
    params={
        "treatment_throughput_capacity": FLOAT,
        "_percent_solids": FLOAT,
        "_liquor_multiplier": POLLUTANT_DICT,
        "process_parameters": NESTED_DICT,  # {pollutant: {constant, exponent}}
    },
    derived={
        # WTW.calculate_volume
        ("process_parameters", "volume"): lambda p: {
            "constant": 1 - p["_percent_solids"] - p["_liquor_multiplier"]["volume"]
        },
    },
    trackers=("current_input", "solids"),
    structural=("end_timestep",),
)

register(
    WWTW,
    WTW.extend(
        # treated is reset in make_discharge rather than end_timestep, so it
        # only behaves as a tracker under the default orchestration. State is
        # the safe choice.
        state={"treated": VQIP},
        mirrors={
            "stormwater_storage_capacity": "stormwater_tank.capacity",
            "stormwater_storage_area": "stormwater_tank.area",
            "stormwater_storage_elevation": "stormwater_tank.datum",
        },
        children=("stormwater_tank",),
        trackers=("liquor_", "previous_input"),  # previous_input is never read
    ),
)

register(
    FWTW,
    WTW.extend(
        # previous_pulled: composition used for the next step's deficit water.
        state={"previous_pulled": VQIP},
        mirrors={
            "service_reservoir_storage_capacity": "service_reservoir_tank.capacity",
            "service_reservoir_storage_area": "service_reservoir_tank.area",
            "service_reservoir_storage_elevation": "service_reservoir_tank.datum",
        },
        children=("service_reservoir_tank",),
        trackers=("treated", "total_deficit", "total_pulled", "unpushed_sludge"),
        structural=("service_reservoir_initial_storage",),
    ),
)

register(
    ResidentialDemand,
    NODE.extend(
        params={
            "population": FLOAT,
            "per_capita": FLOAT,
            "gardening_efficiency": FLOAT,
            "constant_weighting": FLOAT,
            "constant_temp": FLOAT,
            # Additive entries are per person; non-additive are concentrations;
            # the temperature entry is ignored (overwritten).
            "pollutant_load": POLLUTANT_DICT,
        },
        trackers=("total_demand", "total_backup", "total_received"),
        # Only read by Demand.get_demand, which ResidentialDemand overrides.
        unused=("constant_demand",),
    ),
)

# ----------------------------------------------------------------------------
# Land and surfaces
# ----------------------------------------------------------------------------
# A surface is its own tank: capacity = area * depth is derived, and depth is
# derived from each surface type's own depth parameter.

SURFACE = WSIOBJ.extend(
    # total_decayed is set in end_timestep and read by the next Surface.run.
    state={"storage": VQIP, "total_decayed": VQIP},
    params={
        "area": FLOAT,
        "datum": FLOAT,
        "pollutant_load": POLLUTANT_DICT,
        "decays": NESTED_DICT,
    },
    derived={"capacity": lambda p: p["area"] * p["depth"]},
    trackers=("storage_",),
    data=("data_input_dict",),  # monthly, read via parent.monthyear
    structural=(
        "initial_storage",
        "surface",
        "parent",
        "data_input_object",
        "end_timestep",
        "ds",
        # Function lists; the frontend checks them against the known sets.
        "inflows",
        "processes",
        "outflows",
    ),
)

register(
    ImperviousSurface,
    SURFACE.extend(
        params={"pore_depth": FLOAT, "et0_to_e": FLOAT},
        derived={"depth": lambda p: p["pore_depth"]},
        trackers=("evaporation", "precipitation"),
    ),
)

# Shared by PerviousSurface and GrowingSurface, which differ in how the soil
# depth is given (see below).
PERVIOUS = SURFACE.extend(
    params={
        "field_capacity": FLOAT,
        "wilting_point": FLOAT,
        "total_porosity": FLOAT,
        "infiltration_capacity": FLOAT,
        "surface_coefficient": FLOAT,
        "percolation_coefficient": FLOAT,
        "ihacres_p": FLOAT,
        "soil_temp_w_prev": FLOAT,
        "soil_temp_w_air": FLOAT,
        "soil_temp_w_deep": FLOAT,
        "soil_temp_deep": FLOAT,
    },
    derived={
        "subsurface_coefficient": lambda p: 1 - p["percolation_coefficient"],
        # depth (the tank depth) is the soil depth scaled by porosity
        "depth": lambda p: p["soil_depth"] * p["total_porosity"],
        "field_capacity_m": lambda p: p["field_capacity"] * p["soil_depth"],
        "wilting_point_m": lambda p: p["wilting_point"] * p["soil_depth"],
    },
    trackers=("infiltration_excess", "subsurface_flow", "percolation", "tank_recharge"),
)

register(
    PerviousSurface,
    PERVIOUS.extend(
        params={"et0_coefficient": FLOAT},
        # PerviousSurface stores only the porosity-scaled depth; its overrides
        # take the physical depth ("depth" in apply_overrides).
        virtual={"soil_depth": (FLOAT, lambda s: s.depth / s.total_porosity)},
        trackers=("evaporation", "precipitation"),
    ),
)


def _calendar(p):
    # GrowingSurface.infer_sow_harvest_calendar
    return [0, p["sowing_day"], p["harvest_day"], p["harvest_day"] + 1, 365]


GROWING = PERVIOUS.extend(
    state={
        # None before first sowing; None and 0 behave differently.
        "days_after_sow": OPTIONAL_COUNT,
        # Only updated while growing or at harvest; otherwise carried over.
        "crop_cover": FLOAT,
        "ground_cover": FLOAT,
    },
    params={
        "rooting_depth": FLOAT,
        "ET_depletion_factor": FLOAT,
        "crop_factor_stages": FLOAT_LIST,
        "crop_factor_stage_dates": FLOAT_LIST,
        "sowing_day": FLOAT,
        "harvest_day": FLOAT,
        "crop_cover_max": FLOAT,
        "ground_cover_max": FLOAT,
        "satact": FLOAT,
        "thetaupp": FLOAT,
        "thetalow": FLOAT,
        "thetapow": FLOAT,
        "uptake1": FLOAT,
        "uptake2": FLOAT,
        "uptake3": FLOAT,
        "uptake_PNratio": FLOAT,
        "erodibility": FLOAT,
        "sreroexp": FLOAT,
        "cohesion": FLOAT,
        "slope": FLOAT,
        "srfilt": FLOAT,
        "macrofilt": FLOAT,
        "limpar": FLOAT,
        "exppar": FLOAT,
        "hsatINs": FLOAT,
        "denpar": FLOAT,
        "adosorption_nr_limit": FLOAT,
        "kfr": FLOAT,
        "nfr": FLOAT,
        "kadsdes": FLOAT,
        "bulk_density": FLOAT,
    },
    derived={
        # The soil depth is rooting_depth.
        "depth": lambda p: p["rooting_depth"] * p["total_porosity"],
        "field_capacity_m": lambda p: p["field_capacity"] * p["rooting_depth"],
        "wilting_point_m": lambda p: p["wilting_point"] * p["rooting_depth"],
        "harvest_sow_calendar": _calendar,
        "ground_cover_stages": lambda p: [0, 0, p["ground_cover_max"], 0, 0],
        "crop_cover_stages": lambda p: [0, 0, p["crop_cover_max"], 0, 0],
        "autumn_sow": lambda p: p["sowing_day"] > 181,  # day 181, from HYPE
        # GrowingSurface.calculate_available_water
        "total_available_water": lambda p: p["field_capacity_m"] - p["wilting_point_m"],
        "readily_available_water": lambda p: p["total_available_water"]
        * p["ET_depletion_factor"],
    },
    children=("nutrient_pool",),
    # Overwritten every step by calc_crop_cover before being read.
    trackers=("crop_factor", "et0_coefficient"),
    structural=(
        "adsorption_nr_maxiter",  # integer loop bound
        "initial_soil_storage",  # construction only; set only with nitrate
    ),
    optional=("initial_soil_storage",),
)

register(GrowingSurface, GROWING.extend(trackers=("evaporation", "precipitation")))

# Demand runs before Land, so the garden's irrigation demand at step t reads
# evaporation/precipitation from step t-1: state, not trackers.
register(
    GardenSurface,
    GROWING.extend(state={"evaporation": VQIP, "precipitation": VQIP}),
)

register(
    Land,
    NODE.extend(
        mirrors={
            "subsurface_residence_time": "subsurface_runoff.residence_time",
            "percolation_residence_time": "percolation.residence_time",
            "surface_residence_time": "surface_runoff.residence_time",
        },
        children=("surfaces", "subsurface_runoff", "percolation", "surface_runoff"),
        trackers=("running_inflow_mb", "running_outflow_mb"),
        structural=("irrigation_functions",),  # [no-op] unless IrrigationSurfaces
    ),
)

# NutrientPool is a plain class (no empty_vqip_predefined). Several of its
# parameter dicts are shared objects across all pools (mutable defaults);
# restore gives each pool its own copy, which changes no values.
register(
    NutrientPool,
    Spec(
        params={
            "fraction_manure_to_dissolved_inorganic": NUTRIENT,
            "fraction_residue_to_fast": NUTRIENT,
            "fraction_dry_n_to_dissolved_inorganic": FLOAT,
            "degrhpar": NUTRIENT,
            "dishpar": NUTRIENT,
            "minfpar": NUTRIENT,
            "disfpar": NUTRIENT,
            "immobdpar": NUTRIENT,
        },
        derived={
            # NutrientPool.calculate_fraction_parameters
            "fraction_manure_to_fast": lambda p: {
                k: 1 - v for k, v in p["fraction_manure_to_dissolved_inorganic"].items()
            },
            "fraction_residue_to_humus": lambda p: {
                k: 1 - v for k, v in p["fraction_residue_to_fast"].items()
            },
            "fraction_dry_n_to_fast": lambda p: 1
            - p["fraction_dry_n_to_dissolved_inorganic"],
        },
        children=(
            "fast_pool",
            "humus_pool",
            "dissolved_inorganic_pool",
            "dissolved_organic_pool",
            "adsorbed_inorganic_pool",
        ),
        # Overwritten every step (nitrate processes) before being read.
        trackers=("temperature_dependence_factor", "soil_moisture_dependence_factor"),
        structural=("empty_nutrient", "pools"),  # pools aliases the children
    ),
)

register(
    NutrientStore, Spec(state={"storage": NUTRIENT}, structural=("empty_nutrient",))
)
