# Copyright 2022 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Vectors and bases."""

import dataclasses
import functools
from typing import Dict, Iterable, Optional, Sequence, Set, Union

import numpy as np


Name = Union[int, str]
Value = Union[int, float, bool, str, tuple]


@dataclasses.dataclass(frozen=True)
class BasisDirection:
  """Represents a basis direction (no magnitude) in a vector space.

  Attributes:
    name: a unique name for this direction.
    value: used to hold a value one-hot-encoded by this direction. e.g.,
      [BasisDirection("vs_1", True), BasisDirection("vs_1", False)] would be
      basis directions of a subspace called "vs_1" which one-hot-encodes the
      values True and False. If provided, considered part of the name for the
      purpose of disambiguating directions.
  """

  name: Name
  value: Optional[Value] = None

  def __str__(self):
    if self.value is None:
      return str(self.name)
    return f"{self.name}:{self.value}"

  def __lt__(self, other: "BasisDirection") -> bool:
    try:
      return (self.name, self.value) < (other.name, other.value)
    except TypeError:
      return str(self) < str(other)

  def __eq__(self, other):
    return (self.name, self.value) == (other.name, other.value)


@dataclasses.dataclass
class VectorInBasis:
    """A vector (or array of vectors) in a given basis.

  When magnitudes are 1-d, this is a vector.
  When magnitudes are (n+1)-d, this is an array of vectors,
  where the -1th dimension is the basis dimension.

  basis_is_sorted should remain False unless the basis is known to be ordered
  """
    basis_directions: Sequence[BasisDirection]
    magnitudes: np.ndarray
    _basis_is_sorted: bool = False

    def __post_init__(self):
        """Sort basis directions."""
        if not self._basis_is_sorted:
            # Sort basis directions and reorder magnitudes accordingly
            sorted_pairs = sorted(enumerate(self.basis_directions), key=lambda x: x[1])
            sorted_indices = [i for i, _ in sorted_pairs]
            self.basis_directions = [self.basis_directions[i] for i in sorted_indices]
            # Reorder magnitudes according to sorted basis
            if self.magnitudes.size > 0 and len(self.basis_directions) > 1:
                self.magnitudes = np.take(self.magnitudes, sorted_indices, axis=-1)
            self._basis_is_sorted = True

    @functools.cached_property
    def basis_set(self) -> Set[BasisDirection]:
        """basis_directions stored in a set for faster lookups."""
        return set(self.basis_directions)

    @functools.cached_property
    def index_by_direction(self) -> Dict[BasisDirection, int]:
        """Dictionary mapping Basis Directions to their index in self.basis_directions."""
        return {direction: index for index, direction in enumerate(self.basis_directions)}

    def __add__(self, other: 'VectorInBasis') -> 'VectorInBasis':
        """Add two vectors in the same basis."""
        if not isinstance(other, VectorInBasis):
            return NotImplemented
        if self.basis_directions != other.basis_directions:
            raise ValueError("Cannot add vectors with different bases")
        return VectorInBasis(
            list(self.basis_directions),
            self.magnitudes + other.magnitudes,
            _basis_is_sorted=True
        )

    def __radd__(self, other: 'VectorInBasis') -> 'VectorInBasis':
        """Right add two vectors in the same basis."""
        return self.__add__(other)

    def __sub__(self, other: 'VectorInBasis') -> 'VectorInBasis':
        """Subtract two vectors in the same basis."""
        if not isinstance(other, VectorInBasis):
            return NotImplemented
        if self.basis_directions != other.basis_directions:
            raise ValueError("Cannot subtract vectors with different bases")
        return VectorInBasis(
            list(self.basis_directions),
            self.magnitudes - other.magnitudes,
            _basis_is_sorted=True
        )

    def __rsub__(self, other: 'VectorInBasis') -> 'VectorInBasis':
        """Right subtract: other - self."""
        if not isinstance(other, VectorInBasis):
            return NotImplemented
        if self.basis_directions != other.basis_directions:
            raise ValueError("Cannot subtract vectors with different bases")
        return VectorInBasis(
            list(self.basis_directions),
            other.magnitudes - self.magnitudes,
            _basis_is_sorted=True
        )

    def __mul__(self, scalar: float) -> 'VectorInBasis':
        """Multiply vector by scalar."""
        return VectorInBasis(
            list(self.basis_directions),
            self.magnitudes * scalar,
            _basis_is_sorted=True
        )

    def __rmul__(self, scalar: float) -> 'VectorInBasis':
        """Multiply scalar by vector."""
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> 'VectorInBasis':
        """Divide vector by scalar."""
        return VectorInBasis(
            list(self.basis_directions),
            self.magnitudes / scalar,
            _basis_is_sorted=True
        )

    def __neg__(self) -> 'VectorInBasis':
        """Negate the vector."""
        return VectorInBasis(
            list(self.basis_directions),
            -self.magnitudes,
            _basis_is_sorted=True
        )

    def __eq__(self, other: 'VectorInBasis') -> bool:
        """Check equality of two vectors."""
        if not isinstance(other, VectorInBasis):
            return False
        if self.basis_directions != other.basis_directions:
            return False
        return np.array_equal(self.magnitudes, other.magnitudes)

    @classmethod
    def sum(cls, vectors: Sequence['VectorInBasis']) -> 'VectorInBasis':
        """Sum a sequence of vectors."""
        if not vectors:
            raise ValueError("Cannot sum empty sequence of vectors")
        if len(vectors) == 1:
            return vectors[0]
        
        # All vectors must have the same basis
        first_basis = vectors[0].basis_directions
        for v in vectors[1:]:
            if v.basis_directions != first_basis:
                raise ValueError("Cannot sum vectors with different bases")
        
        return VectorInBasis(
            list(first_basis),
            sum(v.magnitudes for v in vectors),
            _basis_is_sorted=True
        )

    @classmethod
    def stack(cls, vectors: Sequence['VectorInBasis'], axis: int = 0) -> 'VectorInBasis':
        """Stack vectors along an axis."""
        if not vectors:
            raise ValueError("Cannot stack empty sequence of vectors")
        if len(vectors) == 1:
            return vectors[0]
        
        # All vectors must have the same basis
        first_basis = vectors[0].basis_directions
        for v in vectors[1:]:
            if v.basis_directions != first_basis:
                raise ValueError("Cannot stack vectors with different bases")
        
        return VectorInBasis(
            list(first_basis),
            np.stack([v.magnitudes for v in vectors], axis=axis),
            _basis_is_sorted=True
        )

    def project(self, basis_container: Union['VectorSpaceWithBasis', Sequence[BasisDirection]]) -> 'VectorInBasis':
        """Project to the basis."""
        if isinstance(basis_container, VectorSpaceWithBasis):
            target_basis = basis_container.basis
        else:
            target_basis = list(basis_container)
        
        # Find which target basis directions are in self
        target_basis_set = set(target_basis)
        common_directions = self.basis_set & target_basis_set
        
        if not common_directions:
            # Return zero vector in target basis
            return VectorInBasis(
                list(target_basis),
                np.zeros(len(target_basis)) if self.magnities.ndim == 1 else np.zeros((len(target_basis),) + self.magnitudes.shape[:-1]),
                _basis_is_sorted=True
            )
        
        # Get indices in target basis
        target_index = {d: i for i, d in enumerate(target_basis)}
        
        # Get indices in current basis
        current_index = self.index_by_direction
        
        # Build magnitudes for target basis
        if self.magnitudes.ndim == 1:
            new_magnitudes = np.zeros(len(target_basis))
            for direction in common_directions:
                new_magnitudes[target_index[direction]] = self.magnitudes[current_index[direction]]
        else:
            # For arrays of vectors, the last axis is the basis dimension
            new_shape = (len(target_basis),) + self.magnitudes.shape[:-1]
            new_magnitudes = np.zeros(new_shape)
            for direction in common_directions:
                new_magnitudes[target_index[direction]] = self.magnitudes[current_index[direction]]
        
        return VectorInBasis(
            list(target_basis),
            new_magnitudes,
            _basis_is_sorted=True
        )

    def add_directions(self, vector: 'VectorInBasis') -> 'VectorInBasis':
        """Equivalent to self += vector.project(self.basis), but more efficient."""
        projected = vector.project(self.basis_directions)
        return VectorInBasis(
            list(self.basis_directions),
            self.magnitudes + projected.magnitudes,
            _basis_is_sorted=True
        )

    def copy_with_new_magnitudes(self, new_magnitudes: np.ndarray) -> 'VectorInBasis':
        """Returns a new VectorInBasis object from this with update magnitudes.

    Maintains any cached attributes we have computed prior

    Args:
      new_magnitudes: numpy array of new magnitudes.
        """
        return VectorInBasis(
            list(self.basis_directions),
            new_magnitudes,
            _basis_is_sorted=True
        )


@dataclasses.dataclass
class VectorSpaceWithBasis:
  """A vector subspace in a given basis."""

  basis: Sequence[BasisDirection]

  def __post_init__(self):
    """Keep basis directions sorted."""
    self.basis = sorted(self.basis)

  def make_vector(self, magnitudes: np.ndarray) -> VectorInBasis:
    """Creates a VectorInBasis from our basis and provided magnitudes."""
    return VectorInBasis(
        list(self.basis), magnitudes=magnitudes, _basis_is_sorted=True
    )

  @property
  def num_dims(self) -> int:
    return len(self.basis)

  @functools.cached_property
  def basis_set(self):
    return set(self.basis)

  @functools.cached_property
  def index_by_direction(self):
    return {direction: index for index, direction in enumerate(self.basis)}

  def __contains__(self, item: Union[VectorInBasis, BasisDirection]) -> bool:
    if isinstance(item, BasisDirection):
      return item in self.basis_set
    # item is a VectorInBasis, and its basis is sorted
    # So, it's enough to compare the lists
    return self.basis == item.basis_directions

  def issubspace(self, other: "VectorSpaceWithBasis") -> bool:
    return self.basis_set.issubset(other.basis_set)

  def basis_vectors(self) -> Sequence[VectorInBasis]:
    basis_vector_magnitudes = list(np.eye(self.num_dims))
    return [self.make_vector(m) for m in basis_vector_magnitudes]

  def vector_from_basis_direction(
      self, basis_direction: BasisDirection
  ) -> VectorInBasis:
    i = self.index_by_direction[basis_direction]
    return self.make_vector(np.eye(self.num_dims)[i])

  def null_vector(self) -> VectorInBasis:
    return self.make_vector(np.zeros(self.num_dims))

  @classmethod
  def from_names(cls, names: Sequence[Name]) -> "VectorSpaceWithBasis":
    """Creates a VectorSpace from a list of names for its basis directions."""
    return cls([BasisDirection(n) for n in names])

  @classmethod
  def from_values(
      cls,
      name: Name,
      values: Iterable[Value],
  ) -> "VectorSpaceWithBasis":
    """Creates a VectorSpace from a list of values for its basis directions."""
    return cls([BasisDirection(name, v) for v in values])


def direct_sum(*vs: VectorSpaceWithBasis) -> VectorSpaceWithBasis:
  """Create a direct sum of the vector spaces.

  Assumes the basis elements of all input vector spaces are
  orthogonal to each other. Maintains the order of the bases.

  Args:
    *vs: the vector spaces to sum.

  Returns:
    the combined vector space.

  Raises:
    Value error in case of overlapping bases.
  """
  # Take the union of all the bases:
  total_basis = sum([v.basis for v in vs], [])

  if len(total_basis) != len(set(total_basis)):
    raise ValueError("Overlapping bases!")

  return VectorSpaceWithBasis(total_basis)


def join_vector_spaces(*vs: VectorSpaceWithBasis) -> VectorSpaceWithBasis:
  """Joins a set of vector spaces allowing them to overlap.

  Assumes the basis elements of all input vector spaces are
  orthogonal to each other. Does not maintain the order of the bases but
  sorts them.

  Args:
    *vs: the vector spaces to sum.

  Returns:
    the combined vector space.
  """
  # Take the union of all the bases:
  total_basis = list(set().union(*[set(v.basis) for v in vs]))
  total_basis = sorted(total_basis)
  return VectorSpaceWithBasis(total_basis)


def ensure_dims(
    vs: VectorSpaceWithBasis,
    num_dims: int,
    name: str = "vector space",
) -> None:
  """Raises ValueError if vs has the wrong number of dimensions."""
  if vs.num_dims != num_dims:
    raise ValueError(
        f"{name} must have num_dims={num_dims}, "
        f"but got {vs.num_dims}: {vs.basis}"
    )
