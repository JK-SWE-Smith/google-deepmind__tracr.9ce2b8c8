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
"""Pieces for making transformers."""

import abc
import dataclasses
from typing import Iterable, List, Optional, Sequence, Union

import numpy as np

from tracr.craft import bases
from tracr.craft import vectorspace_fns

project = vectorspace_fns.project


def _np_softmax(x, axis=-1):
  x_max = np.max(x, axis=axis, keepdims=True)
  return np.exp(x - x_max) / np.sum(np.exp(x - x_max), axis=axis, keepdims=True)


def _np_relu(x):
  return np.where(x > 0, x, 0)


def relu(x: bases.VectorInBasis) -> bases.VectorInBasis:
  return bases.VectorInBasis(x.basis_directions, _np_relu(x.magnitudes))


class Block(abc.ABC):
  """Transformer block, acting on a sequence of vector space elements.

  Attributes:
    residual_space: Vector space that contains all subspaces the Block interacts
      with. This can be either the full residual space of a model or a subspace.
  """
  residual_space: bases.VectorSpaceWithBasis

  @abc.abstractmethod
  def apply(self, x: bases.VectorInBasis) -> bases.VectorInBasis:
    """Applies self to an input."""


@dataclasses.dataclass
class AttentionHead(Block):
    """A transformer attention head."""
    w_qk: vectorspace_fns.ScalarBilinear
    w_ov: vectorspace_fns.Linear
    residual_space: Optional[bases.VectorSpaceWithBasis] = None
    causal: bool = False

    def __post_init__(self):
        """Infer residual stream and typecheck subspaces."""
        if self.residual_space is None:
            self.residual_space = self.w_ov.output_space

        # Typecheck subspaces
        assert self.w_ov.input_space.issubspace(self.residual_space)
        assert self.w_ov.output_space.issubspace(self.residual_space)
        # w_qk takes two inputs - both should be in residual space
        assert self.w_qk.input_space.issubspace(self.residual_space)

    def apply(self, x: bases.VectorInBasis) -> bases.VectorInBasis:
        """Apply attention head to input."""
        # Compute Q and K (query and key)
        # w_qk is a ScalarBilinear that computes attention scores
        qk = self.w_qk(x, x)  # seq_len x seq_len attention matrix
        
        # Apply causal masking if needed
        if self.causal:
            seq_len = qk.magnitudes.shape[-1]
            mask = np.triu(np.full((seq_len, seq_len), -np.inf), k=1)
            qk = bases.VectorInBasis(
                qk.basis_directions,
                qk.magnitudes + mask
            )
        
        # Softmax over the attention scores
        attn_weights = _np_softmax(qk.magnitudes, axis=-1)
        attn_weights = bases.VectorInBasis(qk.basis_directions, attn_weights)
        
        # Compute output using w_ov
        # w_ov takes the input and produces output from attention-weighted values
        out = self.w_ov(x)
        
        # The output of attention is the weighted sum of values
        # Since w_ov is linear, we need to apply the attention weights
        # This is essentially: attention_weights @ values
        # But w_ov already computed values, so we need to combine them
        
        # Actually, looking at the typical attention computation:
        # attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
        # Here w_qk computes QK^T, and we need to apply to V from w_ov
        
        # The correct approach: compute attention scores, then apply to values
        # Since w_ov is Linear, it computes V = W_ov * x
        # Then output = attention_scores @ V
        
        # But wait - w_ov is a Linear that maps to output_space
        # We need to compute: (attention_weights.magnitudes) @ (w_ov(x).magnitudes)
        # And return in the output_space of w_ov
        
        # Actually, let me reconsider. The standard attention is:
        # 1. Q = W_q * x, K = W_k * x, V = W_v * x
        # 2. attention = softmax(QK^T / sqrt(d_k)) * V
        # 3. output = W_o * attention
        
        # Here w_qk is a ScalarBilinear which might combine Q and K computation
        # And w_ov might combine V computation and output projection
        
        # Looking at the signature: w_qk: ScalarBilinear, w_ov: Linear
        # ScalarBilinear takes two vectors and outputs a scalar/vector
        # So w_qk(x, x) gives us attention scores
        # And w_ov(x) gives us values (or value + output projection)
        
        # The output should be: attn_weights applied to w_ov(x)
        # Since w_ov(x) gives us values in the output space
        
        # Actually, I think the correct interpretation is:
        # w_ov computes the values, and we need to apply attention weights to them
        values = self.w_ov(x)
        
        # Apply attention: weighted sum of values
        # attn_weights is seq_len x seq_len, values is seq_len x embedding
        output_magnitudes = np.einsum('ij,jk->ik', attn_weights.magnitudes, values.magnitudes)
        
        out = bases.VectorInBasis(values.basis_directions, output_magnitudes)
        
        # Project to residual space if needed
        if not out.basis_directions == self.residual_space.basis_directions:
            out = project(self.residual_space, out.basis_directions)(out)
        
        return out

    def w_ov_residual(self, x: bases.VectorInBasis) -> bases.VectorInBasis:
        """Wov but acting on the residual space."""
        # w_ov already produces output in the residual space (from __post_init__)
        # But this method ensures we get the output in the residual space basis
        out = self.w_ov(x)
        if not out.basis_directions == self.residual_space.basis_directions:
            out = project(self.residual_space, out.basis_directions)(out)
        return out

    @property
    def num_heads(self) -> int:
        """Number of attention heads."""
        return 1

    def as_multi(self) -> 'MultiAttentionHead':
        """Convert to MultiAttentionHead."""
        return MultiAttentionHead(sub_blocks=[self])


@dataclasses.dataclass
class MultiAttentionHead(Block):
  """Applies attention heads in parallel."""
  sub_blocks: List[Union[AttentionHead, "MultiAttentionHead"]]

  def __post_init__(self):
    spaces = [block.residual_space for block in self.sub_blocks]
    self.residual_space, *others = spaces
    assert all(s == self.residual_space for s in others)

  def apply(self, x: bases.VectorInBasis) -> bases.VectorInBasis:
    # each element is seq_len x embedding
    outs = [block.apply(x) for block in self.sub_blocks]
    return bases.VectorInBasis.sum(outs)  # seq_len x embedding

  @property
  def num_heads(self) -> int:
    return sum(sub_block.num_heads for sub_block in self.sub_blocks)

  def heads(self) -> Iterable[AttentionHead]:
    for sub_block in self.sub_blocks:
      if isinstance(sub_block, AttentionHead):
        yield sub_block
      elif isinstance(sub_block, MultiAttentionHead):
        yield from sub_block.heads()
      else:
        raise NotImplementedError()

  def as_multi(self) -> "MultiAttentionHead":
    return self


@dataclasses.dataclass
class MLP(Block):
  """A transformer MLP block."""
  fst: vectorspace_fns.Linear
  snd: vectorspace_fns.Linear
  residual_space: Optional[bases.VectorSpaceWithBasis] = None

  def __post_init__(self):
    """Typecheck subspaces."""
    if self.residual_space is None:
      self.residual_space = bases.join_vector_spaces(self.fst.input_space,
                                                     self.snd.output_space)

    assert self.fst.output_space == self.snd.input_space
    assert self.fst.input_space.issubspace(self.residual_space)
    assert self.snd.output_space.issubspace(self.residual_space)

  def apply(self, x: bases.VectorInBasis) -> bases.VectorInBasis:
    assert x in self.residual_space

    x = project(self.residual_space, self.fst.input_space)(x)
    hidden = self.fst(x)
    hidden = relu(hidden)
    out = self.snd(hidden)
    return project(self.snd.output_space, self.fst.input_space)(out)

  @classmethod
  def combine_in_parallel(cls, mlps: Sequence["MLP"]) -> "MLP":
    fst = vectorspace_fns.Linear.combine_in_parallel(
        [block.fst for block in mlps])
    snd = vectorspace_fns.Linear.combine_in_parallel(
        [block.snd for block in mlps])
    return cls(fst=fst, snd=snd, residual_space=None)


# Block that fits into a half-layer, without residual connections.
HalfLayerBlock = Union[MLP, AttentionHead, MultiAttentionHead]


@dataclasses.dataclass
class SeriesWithResiduals(Block):
  """A series of blocks with residual connections."""
  blocks: List[HalfLayerBlock]

  def __post_init__(self):
    spaces = [block.residual_space for block in self.blocks]
    self.residual_space = bases.join_vector_spaces(*spaces)

  def apply(self, x: bases.VectorInBasis) -> bases.VectorInBasis:
    x = x.project(self.residual_space)
    for block in self.blocks:
      x_in = x.project(block.residual_space)
      x_out = block.apply(x_in).project(self.residual_space)
      x = x + x_out
    return x
