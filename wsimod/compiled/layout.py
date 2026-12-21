"""VQIP array layout for the compiled backend.

A VQIP is a float64 array whose last axis is laid out as

    [volume, *additive pollutants, *non-additive pollutants]

matching WSIMOD's dict representation exactly:

- additive pollutants are stored as **mass totals**,
- non-additive pollutants (e.g. temperature, DO, pH) are stored as
  **concentrations**. WSIMOD blends them by volume when summing and leaves
  them unchanged when extracting, distilling or changing volume. Storing them
  as concentrations (not volume-weighted) is what keeps those semantics
  exact, including at zero volume, where WSIMOD keeps the concentration.

The layout is fixed when a model is compiled. It is immutable and hashable,
so it can be passed to jitted functions as a static argument.
"""

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from wsimod.core import constants


@dataclass(frozen=True)
class VQIPLayout:
    """Order and kind of every entry in a VQIP array."""

    additive: Tuple[str, ...]
    non_additive: Tuple[str, ...]

    def __post_init__(self):
        names = self.additive + self.non_additive
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate pollutants in layout: {names}")
        if "volume" in names:
            raise ValueError("'volume' is not a pollutant")

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_pollutants(
        cls,
        pollutants: Sequence[str],
        non_additive: Optional[Sequence[str]] = None,
    ) -> "VQIPLayout":
        """Layout from a pollutant list, keeping its order within each block.

        Args:
            pollutants: every pollutant in the VQIP.
            non_additive: which of them are non-additive. Defaults to those in
                WSIMOD's `constants.NON_ADDITIVE_POLLUTANTS`.
        """
        pollutants = tuple(pollutants)
        if non_additive is None:
            non_additive = [
                p for p in pollutants if p in constants.NON_ADDITIVE_POLLUTANTS
            ]
        missing = set(non_additive) - set(pollutants)
        if missing:
            raise ValueError(f"non-additive pollutants not in pollutants: {missing}")
        na = set(non_additive)
        return cls(
            additive=tuple(p for p in pollutants if p not in na),
            non_additive=tuple(p for p in pollutants if p in na),
        )

    @classmethod
    def from_constants(cls) -> "VQIPLayout":
        """Layout matching WSIMOD's current global pollutant settings."""
        return cls.from_pollutants(
            constants.POLLUTANTS, non_additive=constants.NON_ADDITIVE_POLLUTANTS
        )

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    @property
    def pollutants(self) -> Tuple[str, ...]:
        return self.additive + self.non_additive

    @property
    def names(self) -> Tuple[str, ...]:
        """Names of every entry, in array order."""
        return ("volume",) + self.pollutants

    @property
    def size(self) -> int:
        return 1 + len(self.additive) + len(self.non_additive)

    @property
    def add(self) -> slice:
        """Slice of the additive pollutants."""
        return slice(1, 1 + len(self.additive))

    @property
    def na(self) -> slice:
        """Slice of the non-additive pollutants."""
        return slice(1 + len(self.additive), self.size)

    @property
    def conserved(self) -> slice:
        """Slice of the conserved quantities: volume and additive masses."""
        return slice(0, 1 + len(self.additive))

    def index(self, name: str) -> int:
        return self.names.index(name)

    # ------------------------------------------------------------------
    # Conversion to and from WSIMOD dicts
    # ------------------------------------------------------------------

    def to_array(self, vqip: Mapping[str, float]) -> np.ndarray:
        """Convert a WSIMOD VQIP dict to an array (missing entries are 0)."""
        return np.array([float(vqip.get(n, 0.0)) for n in self.names])

    def to_dict(self, array) -> dict:
        """Convert a single VQIP array to a WSIMOD dict."""
        array = np.asarray(array)
        if array.shape != (self.size,):
            raise ValueError(f"expected shape ({self.size},), got {array.shape}")
        return {n: float(v) for n, v in zip(self.names, array)}
