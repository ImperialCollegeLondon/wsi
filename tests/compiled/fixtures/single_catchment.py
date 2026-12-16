"""Single-catchment test model for the compiled backend.

A synthetic, deterministic catchment that exercises every MVP component and
closes the water balance with one outlet:

    land_to_river      Land         -> River        (surface + subsurface runoff)
    land_to_gw         Land         -> Groundwater  (percolation)
    land_to_sewer      Land         -> Sewer        (impervious runoff)
    gw_to_river        Groundwater  -> River        (baseflow)
    river_to_reservoir River        -> Reservoir    (pull only: abstraction, capped)
    river_to_mixer     River        -> Mixer        (river discharge)
    reservoir_to_fwtw  Reservoir    -> FWTW
    fwtw_to_dist       FWTW         -> Distribution
    fwtw_to_sewer      FWTW         -> Sewer        (treatment losses)
    dist_to_demand     Distribution -> Demand
    demand_to_sewer    Demand       -> Sewer        (foul)
    demand_to_land     Demand       -> Land         (garden irrigation)
    sewer_to_wwtw      Sewer        -> WWTW         (high preference)
    sewer_overflow     Sewer        -> Mixer        (low preference, CSO)
    wwtw_to_mixer      WWTW         -> Mixer
    mixer_to_outlet    Mixer        -> Waste        (outlet)

Water enters only as precipitation (Land) and FWTW "via other means" deficit
supply, and leaves only as evaporation, the Waste outlet and treatment
solids/losses.

Land has four surfaces: pervious grassland, impervious urban, an arable
GrowingSurface (maize calendar, fertiliser and manure) and a GardenSurface
irrigated by the Demand. The pollutants include the nitrogen species, so River
biochemistry, the nutrient pools and the nitrite step all run. The layout is a
subset of WSIMOD's defaults (no do, ph or cod), so it also tests a
user-defined VQIP layout.

Usage:
    model = build_model()               # sets wsimod.core.constants pollutants!
    flows, tanks, _, surfaces = model.run(**RUN_KWARGS)
"""

import numpy as np
import pandas as pd

from wsimod.arcs.arcs import Arc
from wsimod.core import constants
from wsimod.nodes.demand import ResidentialDemand
from wsimod.nodes.land import Land
from wsimod.nodes.nodes import Node
from wsimod.nodes.sewer import Sewer
from wsimod.nodes.storage import Groundwater, Reservoir, River
from wsimod.nodes.waste import Waste
from wsimod.nodes.wtw import FWTW, WWTW
from wsimod.orchestration.model import Model

ADDITIVE = [
    "phosphate",
    "org-phosphorus",
    "ammonia",
    "nitrate",
    "nitrite",
    "org-nitrogen",
    "solids",
    "bod",
]
NON_ADDITIVE = ["temperature"]
POLLUTANTS = ADDITIVE + NON_ADDITIVE

START = "2000-01-01"
N_YEARS = 5
SEED = 20261214

STORAGE_NODES = ["groundwater", "river", "reservoir"]
SURFACES = [
    ("land", "rural"),
    ("land", "urban"),
    ("land", "arable"),
    ("land", "garden"),
]
RUN_KWARGS = dict(
    record_all=True,
    record_tanks=STORAGE_NODES,
    record_surfaces=SURFACES,
    verbose=False,
)


def set_pollutants():
    """Set the MVP pollutant layout globally in wsimod.core.constants."""
    constants.POLLUTANTS = list(POLLUTANTS)
    constants.ADDITIVE_POLLUTANTS = list(ADDITIVE)
    constants.NON_ADDITIVE_POLLUTANTS = list(NON_ADDITIVE)


def make_forcing(start=START, n_years=N_YEARS, seed=SEED):
    """Synthetic daily forcing: precipitation and et0 in metres, temperature in C.

    Precipitation follows a two-state Markov chain for wet/dry days with gamma
    amounts (mean about 2.2 mm/day overall). et0 and temperature follow annual
    sinusoids plus noise.
    """
    dates = pd.date_range(start, periods=int(365.25 * n_years), freq="D")
    n = len(dates)
    rng = np.random.default_rng(seed)
    doy = dates.dayofyear.to_numpy()
    season = np.sin(2 * np.pi * (doy - 80) / 365.25)  # +1 mid-summer

    wet = np.zeros(n, dtype=bool)
    for i in range(1, n):
        p_wet = 0.65 if wet[i - 1] else 0.3
        wet[i] = rng.random() < p_wet
    precip_mm = np.where(wet, rng.gamma(shape=0.8, scale=5.5, size=n), 0.0)

    et0_mm = np.clip(2.0 + 1.5 * season + rng.normal(0, 0.3, n), 0.1, None)
    temperature = 10.5 + 7.5 * season + rng.normal(0, 1.5, n)

    return pd.DataFrame(
        {
            "precipitation": precip_mm * constants.MM_TO_M,
            "et0": et0_mm * constants.MM_TO_M,
            "temperature": temperature,
        },
        index=dates,
    )


def to_data_input_dict(forcing):
    """Convert a forcing DataFrame to WSIMOD's {(variable, date): value} dict."""
    return {
        (var, date): float(value)
        for var in forcing.columns
        for date, value in forcing[var].items()
    }


def surface_input_data(dates, seed=SEED):
    """Monthly deposition, fertiliser and manure for the growing surfaces.

    Returns WSIMOD's {(variable, Period): value} dict in kg/m2/day.
    Fertiliser and manure are applied in spring only.
    """
    months = pd.period_range(dates[0], dates[-1], freq="M")
    rng = np.random.default_rng(seed + 1)
    base = {"nhx": 2e-7, "noy": 1.5e-7, "srp": 3e-8}
    data = {}
    for month in months:
        spring = month.month in (3, 4, 5)
        for pol, amount in base.items():
            noise = rng.uniform(0.8, 1.2)
            data[(f"{pol}-dry", month)] = 0.01 * amount * noise
            data[(f"{pol}-wet", month)] = 0.02 * amount * noise
            data[(f"{pol}-fertiliser", month)] = amount * noise if spring else 0.0
            data[(f"{pol}-manure", month)] = 0.5 * amount * noise if spring else 0.0
    return data


# Maize (as in docs/demo/scripts/land_demo.py)
MAIZE = dict(
    crop_factor_stages=[0.0, 0.0, 0.3, 0.3, 1.2, 1.2, 0.325, 0.0, 0.0],
    crop_factor_stage_dates=[0, 90, 91, 121, 161, 213, 244, 245, 366],
    sowing_day=91,
    harvest_day=244,
    ET_depletion_factor=0.55,
    rooting_depth=0.5,
)


def build_model(start=START, n_years=N_YEARS, seed=SEED):
    """Build the single-catchment model. Sets the MVP pollutants globally."""
    set_pollutants()
    forcing = make_forcing(start, n_years, seed)
    data = to_data_input_dict(forcing)

    surface_data = surface_input_data(forcing.index, seed)

    deposition = {
        "phosphate": 1e-9,
        "ammonia": 4e-9,
        "nitrate": 3e-9,
        "solids": 2e-7,
        "bod": 3e-8,
    }  # kg/m2/day
    pervious_area = 4e7  # m2
    impervious_area = 1e7  # m2
    arable_area = 3.5e7  # m2
    garden_area = 5e6  # m2
    land = Land(
        name="land",
        data_input_dict=data,
        surfaces=[
            {
                "type_": "PerviousSurface",
                "surface": "rural",
                "area": pervious_area,
                "depth": 0.5,
                "field_capacity": 0.3,
                "wilting_point": 0.12,
                "infiltration_capacity": 0.05,
                "surface_coefficient": 0.05,
                "percolation_coefficient": 0.6,
                "et0_coefficient": 0.8,
                "ihacres_p": 8,
                "pollutant_load": deposition,
                "initial_storage": pervious_area * 0.5 * 0.25,
            },
            {
                "type_": "ImperviousSurface",
                "surface": "urban",
                "area": impervious_area,
                "pore_depth": 0.002,
                "et0_to_e": 0.9,
                "pollutant_load": deposition,
            },
            {
                "type_": "GrowingSurface",
                "surface": "arable",
                "area": arable_area,
                "field_capacity": 0.3,
                "wilting_point": 0.12,
                "infiltration_capacity": 0.05,
                "surface_coefficient": 0.05,
                "percolation_coefficient": 0.6,
                "ihacres_p": 8,
                "data_input_dict": surface_data,
                "initial_storage": arable_area * 0.5 * 0.25,
                "initial_soil_storage": {  # kg in the soil at the start
                    "phosphate": 1e-4 * arable_area,
                    "ammonia": 5e-5 * arable_area,
                    "nitrate": 5e-5 * arable_area,
                    "nitrite": 1e-6 * arable_area,
                    "org-nitrogen": 2e-4 * arable_area,
                    "org-phosphorus": 5e-5 * arable_area,
                },
                **MAIZE,
            },
            {
                "type_": "GardenSurface",
                "surface": "garden",
                "area": garden_area,
                "rooting_depth": 0.4,
                "ET_depletion_factor": 0.5,
                "field_capacity": 0.3,
                "wilting_point": 0.12,
                "data_input_dict": surface_data,
                "initial_storage": garden_area * 0.4 * 0.2,
            },
        ],
    )

    groundwater = Groundwater(
        name="groundwater",
        capacity=2e9,
        area=1e8,
        residence_time=60,
        initial_storage=1.5e6,
    )
    river = River(name="river", length=10000, width=15, damp=0.1, data_input_dict=data)
    reservoir = Reservoir(
        name="reservoir",
        capacity=5e6,
        area=8e5,
        datum=60,
        initial_storage=4e6,
    )
    fwtw = FWTW(
        name="fwtw",
        treatment_throughput_capacity=2.5e4,
        service_reservoir_storage_capacity=5e4,
        service_reservoir_storage_area=1e4,
        service_reservoir_initial_storage=4e4,
    )
    distribution = Node(name="distribution")
    per_person = {  # kg/person/day, temperature in C
        "phosphate": 2e-3,
        "org-phosphorus": 5e-4,
        "ammonia": 8e-3,
        "nitrate": 1e-4,
        "nitrite": 1e-5,
        "org-nitrogen": 3e-3,
        "solids": 6e-2,
        "bod": 6e-2,
        "temperature": 0,
    }
    demand = ResidentialDemand(
        name="demand",
        population=1e5,
        per_capita=0.15,
        pollutant_load=per_person,
        data_input_dict=data,
    )
    sewer = Sewer(
        name="sewer",
        capacity=5e5,
        pipe_timearea={0: 0.8, 1: 0.15, 2: 0.05},
    )
    wwtw = WWTW(
        name="wwtw",
        treatment_throughput_capacity=3e4,
        stormwater_storage_capacity=1e4,
        stormwater_storage_area=5e3,
    )
    mixer = Node(name="mixer")
    outlet = Waste(name="outlet")

    nodes = [
        land,
        groundwater,
        river,
        reservoir,
        fwtw,
        distribution,
        demand,
        sewer,
        wwtw,
        mixer,
        outlet,
    ]

    arcs = [
        Arc(name="land_to_river", in_port=land, out_port=river),
        Arc(name="land_to_gw", in_port=land, out_port=groundwater),
        Arc(name="land_to_sewer", in_port=land, out_port=sewer),
        Arc(name="gw_to_river", in_port=groundwater, out_port=river),
        Arc(
            name="river_to_reservoir",
            in_port=river,
            out_port=reservoir,
            capacity=3e4,
        ),
        Arc(name="river_to_mixer", in_port=river, out_port=mixer),
        Arc(name="reservoir_to_fwtw", in_port=reservoir, out_port=fwtw),
        Arc(name="fwtw_to_dist", in_port=fwtw, out_port=distribution),
        Arc(name="fwtw_to_sewer", in_port=fwtw, out_port=sewer),
        Arc(name="dist_to_demand", in_port=distribution, out_port=demand),
        Arc(name="demand_to_sewer", in_port=demand, out_port=sewer),
        Arc(name="demand_to_land", in_port=demand, out_port=land),
        Arc(name="sewer_to_wwtw", in_port=sewer, out_port=wwtw, preference=1e10),
        Arc(name="sewer_overflow", in_port=sewer, out_port=mixer, preference=1e-10),
        Arc(name="wwtw_to_mixer", in_port=wwtw, out_port=mixer),
        Arc(name="mixer_to_outlet", in_port=mixer, out_port=outlet),
    ]

    model = Model()
    model.add_instantiated_nodes(nodes)
    model.add_instantiated_arcs(arcs)
    model.dates = list(forcing.index)
    return model
