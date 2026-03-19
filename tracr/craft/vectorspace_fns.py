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
"""Functions on vector spaces."""

import abc
import dataclasses
from typing import Callable, Sequence

import numpy as np
from tracr.craft import bases

VectorSpaceWithBasis = bases.VectorSpaceWithBasis
VectorInBasis = bases.VectorInBasis
BasisDirection = bases.BasisDirection


class VectorFunction(abc.ABC):
  """A function that acts on vectors."""

  input_space: VectorSpaceWithBasis
  output_space: VectorSpaceWithBasis

  @abc.abstractmethod
  def __call__(self, x: VectorInBasis) -> VectorInBasis:
    """Evaluates the function."""


class Linear(VectorFunction):
    """A linear function."""

    def __init__(self, input_space: VectorSpaceWithBasis, output_space:
        VectorSpaceWithBasis, matrix: np.ndarray):
        """Initialises.

    Args:
      input_space: The input vector space.
      output_space: The output vector space.
      matrix: a [input, output] matrix acting in a (sorted) basis.
    """
        self.input_space = input_space
        self.output_space = output_space
        self.matrix = matrix

    def __post_init__(self) -> None:
        """Validates the matrix dimensions."""
        input_size, output_size = self.matrix.shape
        assert input_size == self.input_space.num_dims
        assert output_size == self.output_space.num_dims

    def __call__(self, x: VectorInBasis) -> VectorInBasis:
        """Applies the linear transformation to a vector."""
        if x not in self.input_space:
            raise TypeError(f"x={x} not in self.input_space={self.input_space}.")
        
        # Compute output magnitudes: matrix @ input magnitudes
        output_magnitudes = self.matrix @ x.magnitudes
        
        # Return vector in output space
        return self.output_space.vector_from_basis_direction(output_magnitudes)

    @classmethod
    def from_action(cls, input_space: VectorSpaceWithBasis, output_space:
        VectorSpaceWithBasis, action: Callable[[BasisDirection], VectorInBasis]
        ) -> 'Linear':
        """Creates a Linear from an action function."""
        # Initialize zero matrix of shape [input_dims, output_dims]
        matrix = np.zeros((input_space.num_dims, output_space.num_dims))
        
        # Fill in the matrix by applying action to each input basis direction
        for i, input_direction in enumerate(input_space.basis):
            output_vector = action(input_direction)
            matrix[i, :] = output_vector.magnitudes
        
        return cls(input_space, output_space, matrix)

    @classmethod
    def combine_in_parallel(cls, fns: Sequence['Linear']) -> 'Linear':
        """Combines multiple parallel linear functions into a single one."""
        if not fns:
            raise ValueError("Cannot combine empty sequence of linear functions.")
        
        # All functions must have the same input and output spaces
        input_space = fns[0].input_space
        output_space = fns[0].output_space
        
        for fn in fns:
            if fn.input_space != input_space:
                raise ValueError("All functions must have the same input space.")
            if fn.output_space != output_space:
                raise ValueError("All functions must have the same output space.")
        
        # Stack matrices vertically
        combined_matrix = np.vstack([fn.matrix for fn in fns])
        
        return cls(input_space, output_space, combined_matrix)


def project(
    from_space: VectorSpaceWithBasis,
    to_space: VectorSpaceWithBasis,
) -> Linear:
  """Creates a projection."""

  def action(direction: bases.BasisDirection) -> VectorInBasis:
    if direction in to_space:
      return to_space.vector_from_basis_direction(direction)
    else:
      return to_space.null_vector()

  return Linear.from_action(from_space, to_space, action=action)


@dataclasses.dataclass
class ScalarBilinear:
  """A scalar-valued bilinear operator."""

  left_space: VectorSpaceWithBasis
  right_space: VectorSpaceWithBasis
  matrix: np.ndarray

  def __post_init__(self):
    """Ensure matrix acts in sorted bases and typecheck sizes."""
    left_size, right_size = self.matrix.shape
    assert left_size == self.left_space.num_dims
    assert right_size == self.right_space.num_dims

  def __call__(self, x: VectorInBasis, y: VectorInBasis) -> float:
    """Describes the action of the operator on vectors."""
    if x not in self.left_space:
      raise TypeError(f"x={x} not in self.left_space={self.left_space}.")
    if y not in self.right_space:
      raise TypeError(f"y={y} not in self.right_space={self.right_space}.")
    return (x.magnitudes.T @ self.matrix @ y.magnitudes).item()

  @classmethod
  def from_action(
      cls,
      left_space: VectorSpaceWithBasis,
      right_space: VectorSpaceWithBasis,
      action: Callable[[BasisDirection, BasisDirection], float],
  ) -> "ScalarBilinear":
    """from_action(l, r)(action) creates a ScalarBilinear."""

    matrix = np.zeros((left_space.num_dims, right_space.num_dims))
    for i, left_direction in enumerate(left_space.basis):
      for j, right_direction in enumerate(right_space.basis):
        matrix[i, j] = action(left_direction, right_direction)

    return ScalarBilinear(left_space, right_space, matrix)
