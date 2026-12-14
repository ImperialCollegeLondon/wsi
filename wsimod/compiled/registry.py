"""Registry of supported WSIMOD classes and how their attributes are compiled.

Every supported class has a `Spec` that classifies **every** instance
attribute into exactly one category:

- `state`: values that carry over between timesteps (tank storage, queues,
  lagged values). Captured into the compiled initial state and written back.
- `params`: independent numeric parameters: the values a user sets (the same
  names WSIMOD's `apply_overrides` accepts, where it has them). They become
  the leaves of the parameter pytree.
- `derived`: attributes WSIMOD computes from parameters (a surface tank's
  `capacity = area * depth`, `field_capacity_m`, crop calendars). Each has a
  formula `f(p)` over the object's parameters; they are not parameters
  themselves, so calibrating `field_capacity` moves `field_capacity_m` with
  it, as `apply_overrides` would. A target may also be a dict entry,
  `(attr, key)`: that entry is left out when `attr` is captured; or a
  child's attribute, `"child.attr"`: the parent then owns that value, which
  is not captured as the child's parameter (River's tank area is the River's
  `length * width`).
- `mirrors`: attributes that copy a child's parameter (a Storage node's
  `capacity` is its tank's `capacity`). The child's value is the parameter;
  the mirror is rewritten from it on restore.
- `virtual`: parameters that are not stored as attributes but can be read
  from them, `name -> (kind, getter)`. PerviousSurface stores only the
  porosity-scaled depth, but its overrides (and its derived values) are in
  terms of the physical soil depth.
- `unused`: inputs current WSIMOD code never reads (or that a class
  overrides away). Excluded from the compiled model, so calibration can't
  tune values that do nothing. Custom node support may revisit these.
- `children`: attributes holding other WSIMOD objects (a node's tank, a
  surface list), which are compiled with their own specs.
- `trackers`: per-timestep diagnostics that WSIMOD resets every timestep
  (mass-balance accumulators, arc flows). They hold no state between
  timesteps; arc flows are reported as outputs instead.
- `data`: input time series (`data_input_dict`), compiled into the forcing
  array.
- `structural`: names, references, handlers, mass-balance closures, the
  current time and construction-only settings. Not numeric parameters.

The registry uses exact types (`type(obj) is cls`), never `isinstance`, so a
user subclass that might override behaviour is never compiled by mistake,
and never class names (`ResidentialDemand` renames itself to "Demand").

`unclassified(obj)` lists attributes a spec doesn't account for. Tests run it
on every object of the reference models, so a WSIMOD change that adds an
attribute is caught instead of silently ignored.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Tuple, Union

# Kinds of state and parameter values
VQIP = "vqip"  # WSIMOD VQIP dict -> array (layout.size,)
FLOAT = "float"  # number -> scalar
QUEUE = "queue"  # AltQueueArc queue {delay: VQIP} -> array (n_slots, layout.size)
POLLUTANT_DICT = "pollutant_dict"  # {pollutant: number} -> array over pollutants
TIMEAREA = "timearea"  # {delay: fraction} -> array over delays
FLOAT_LIST = "float_list"  # growing/rolling list of numbers -> 1-D array
NESTED_DICT = "nested_dict"  # {key: {subkey: number}} -> 1-D array over pairs
NUTRIENT = "nutrient"  # NutrientStore {"N": x, "P": y} -> array over nutrients
OPTIONAL_COUNT = "optional_count"  # None | int >= 0 -> scalar, None as -1

KINDS = {
    VQIP,
    FLOAT,
    QUEUE,
    POLLUTANT_DICT,
    TIMEAREA,
    FLOAT_LIST,
    NESTED_DICT,
    NUTRIENT,
    OPTIONAL_COUNT,
}

Target = Union[str, Tuple[str, Any]]
Formula = Callable[[Mapping[str, Any]], Any]

_DICT_FIELDS = ("state", "params", "derived", "mirrors", "virtual")
_TUPLE_FIELDS = ("unused", "children", "trackers", "data", "structural", "optional")


@dataclass(frozen=True)
class Spec:
    """Classification of every instance attribute of one exact class."""

    state: Mapping[str, str] = field(default_factory=dict)
    params: Mapping[str, str] = field(default_factory=dict)
    derived: Mapping[Target, Formula] = field(default_factory=dict)
    mirrors: Mapping[str, str] = field(default_factory=dict)  # attr -> "child.attr"
    virtual: Mapping[str, Tuple[str, Callable[[Any], Any]]] = field(
        default_factory=dict
    )
    unused: Tuple[str, ...] = ()
    children: Tuple[str, ...] = ()
    trackers: Tuple[str, ...] = ()
    data: Tuple[str, ...] = ()
    structural: Tuple[str, ...] = ()
    # Classified attributes that some instances legitimately lack (set only
    # under some options). Must not be state or params.
    optional: Tuple[str, ...] = ()
    # The class stores arbitrary constructor kwargs as attributes (Arc does
    # `self.__dict__.update(kwargs)`). Extra attributes holding plain values
    # (str, number, None) are then user metadata the class's own code never
    # reads, and are allowed.
    metadata: bool = False

    def __post_init__(self):
        for kinds in (self.state, self.params):
            bad = {k: v for k, v in kinds.items() if v not in KINDS}
            if bad:
                raise ValueError(f"unknown kinds: {bad}")
        bad = {k: v for k, (v, _) in self.virtual.items() if v not in KINDS}
        if bad:
            raise ValueError(f"unknown kinds: {bad}")
        names = self._attribute_names()
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise ValueError(f"attributes classified more than once: {dup}")
        for target in self.derived:
            if isinstance(target, tuple) and target[0] not in self.params:
                raise ValueError(f"derived dict entry of a non-parameter: {target}")
        clash = set(self.virtual) & set(names)
        if clash:
            raise ValueError(f"virtual parameters shadow attributes: {clash}")
        bad = (set(self.optional) - set(names)) | (
            set(self.optional) & (set(self.state) | set(self.params))
        )
        if bad:
            raise ValueError(f"optional must be classified, non-numeric: {bad}")

    def _attribute_names(self):
        return (
            list(self.state)
            + list(self.params)
            + [t for t in self.derived if isinstance(t, str) and "." not in t]
            + list(self.mirrors)
            + list(self.unused)
            + list(self.children)
            + list(self.trackers)
            + list(self.data)
            + list(self.structural)
        )

    @property
    def classified(self):
        return set(self._attribute_names())

    @property
    def all_params(self) -> Dict[str, str]:
        """Independent parameters: attributes and virtual parameters."""
        return {**self.params, **{k: v for k, (v, _) in self.virtual.items()}}

    def extend(self, **more) -> "Spec":
        """A new spec with extra attributes added to some categories.

        Dict categories merge, so a subclass can replace a parent's formula
        for the same target.
        """
        kw = {}
        for name in _DICT_FIELDS:
            kw[name] = {**getattr(self, name), **more.pop(name, {})}
        for name in _TUPLE_FIELDS:
            kw[name] = tuple(getattr(self, name)) + tuple(more.pop(name, ()))
        kw["metadata"] = more.pop("metadata", self.metadata)
        if more:
            raise TypeError(f"unknown spec categories: {set(more)}")
        return Spec(**kw)


def evaluate_derived(spec: Spec, lookup: Callable[[str], Any]) -> Dict[Target, Any]:
    """Evaluate every derived formula of a spec.

    `lookup(name)` returns a parameter (or other input) value. Formulas may
    read other derived values (a surface's `capacity` reads the `depth` that
    PerviousSurface derives); these are resolved on demand, so formulas from
    different classes in an inheritance chain need no explicit order.
    """
    cache: Dict[Target, Any] = {}
    active = set()

    class Inputs(Mapping):
        def __getitem__(self, name):
            if name in spec.derived:
                if name not in cache:
                    if name in active:
                        raise ValueError(f"cyclic derived formulas at {name}")
                    active.add(name)
                    cache[name] = spec.derived[name](self)
                    active.discard(name)
                return cache[name]
            return lookup(name)

        def __iter__(self):
            raise TypeError("derived formula inputs cannot be iterated")

        def __len__(self):
            raise TypeError("derived formula inputs have no length")

    inputs = Inputs()
    return {target: inputs[target] for target in spec.derived}


def child_claims(spec: Spec) -> Dict[str, set]:
    """Child attributes a spec derives: {child name: {attribute, ...}}."""
    out: Dict[str, set] = {}
    for target in spec.derived:
        if isinstance(target, str) and "." in target:
            child, attr = target.split(".")
            out.setdefault(child, set()).add(attr)
    return out


REGISTRY: Dict[type, Spec] = {}


def register(cls: type, spec: Spec) -> None:
    """Register the spec for an exact class (replacing any existing one)."""
    REGISTRY[cls] = spec


def spec_for(obj) -> Spec:
    """The spec for obj's exact class, or KeyError if unsupported."""
    return REGISTRY[type(obj)]


def is_supported(obj) -> bool:
    return type(obj) in REGISTRY


def unclassified(obj):
    """Instance attributes of obj that its spec doesn't classify."""
    spec = spec_for(obj)
    extra = set(vars(obj)) - spec.classified
    if spec.metadata:
        extra = {a for a in extra if not _is_plain(getattr(obj, a))}
    return sorted(extra)


def _is_plain(value):
    return value is None or isinstance(value, (str, int, float, bool))


def declared_but_missing(obj):
    """Attributes a spec classifies (and requires) that obj doesn't have."""
    spec = spec_for(obj)
    return sorted(spec.classified - set(spec.optional) - set(vars(obj)))


# Importing the specs module registers the supported classes.
from . import specs  # noqa: E402, F401
