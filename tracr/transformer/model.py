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
"""Didactic example of an autoregressive Transformer-based language model.

Glossary of shapes:
- B: Batch size.
- T: Sequence length.
- D: Model embedding size.
- H: Number of attention heads.
- V: Vocabulary size.

Forked from: haiku.examples.transformer.model
"""

import collections
import dataclasses
from typing import Callable, List, Optional

import chex
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from tracr.transformer import attention

# hk.Modules are not always callable: github.com/deepmind/dm-haiku/issues/52
# Ideally, we'd want a type:
# CallableHaikuModule = Intersection[Callable[..., jax.Array], hk.Module]
# But Intersection does not exist (yet): github.com/python/typing/issues/213
CallableHaikuModule = Callable[..., jax.Array]


@chex.dataclass
class TransformerOutput:
  layer_outputs: List[jax.Array]  # [B, T, D]
  residuals: List[jax.Array]  # [B, T, D]
  attn_logits: List[jax.Array]  # [B, H, T, T]
  output: jax.Array  # [B, T, D]
  input_embeddings: jax.Array  # [B, T, D]


@dataclasses.dataclass
class TransformerConfig:
  num_heads: int
  num_layers: int
  key_size: int
  mlp_hidden_size: int
  dropout_rate: float
  activation_function: Callable[[jax.Array], jax.Array] = jax.nn.gelu
  layer_norm: bool = True
  causal: bool = False


@dataclasses.dataclass
class Transformer(hk.Module):
  """A transformer stack."""

  config: TransformerConfig
  name: Optional[str] = None

def __call__(self, embeddings: jax.Array, mask: jax.Array, *, use_dropout:
    bool=True) -> TransformerOutput:
    """Transforms input embedding sequences to output embedding sequences."""
    input_embeddings = embeddings
    
    layer_outputs = []
    residuals = []
    attn_logits = []
    
    x = embeddings
    
    # Prepare attention mask: [B, T] -> [B, 1, 1, T]
    attention_mask = mask[:, jnp.newaxis, jnp.newaxis, :]
    attention_mask = jnp.where(attention_mask == 0, -1e9, 0.0)
    
    # Apply causal masking if needed
    if self.config.causal:
        seq_len = embeddings.shape[1]
        causal_mask = jnp.tril(jnp.ones((seq_len, seq_len)))
        causal_mask = causal_mask[jnp.newaxis, jnp.newaxis, :, :]
        attention_mask = attention_mask * causal_mask
    
    # Build each transformer layer
    for _ in range(self.config.num_layers):
        # Multi-head self-attention
        attn_module = hk.MultiHeadAttention(
            num_heads=self.config.num_heads,
            key_size=self.config.key_size,
        )
        attn_output, attn_weights = attn_module(x, x, x, mask=attention_mask)
        
        attn_logits.append(attn_weights)
        
        if use_dropout:
            attn_output = hk.dropout(hk.next_rng_key(), self.config.dropout_rate, attn_output)
        
        # Residual connection and layer norm
        x = x + attn_output
        if self.config.layer_norm:
            x = hk.LayerNorm(
                axis=-1,
                create_scale=True,
                create_offset=True,
            )(x)
        
        residuals.append(x)
        
        # Feedforward network
        mlp = hk.Sequential([
            hk.Linear(self.config.mlp_hidden_size),
            self.config.activation_function,
            hk.Linear(embeddings.shape[-1]),
        ])
        ff_output = mlp(x)
        
        if use_dropout:
            ff_output = hk.dropout(hk.next_rng_key(), self.config.dropout_rate, ff_output)
        
        # Residual connection and layer norm
        x = x + ff_output
        if self.config.layer_norm:
            x = hk.LayerNorm(
                axis=-1,
                create_scale=True,
                create_offset=True,
            )(x)
        
        layer_outputs.append(x)
    
    return TransformerOutput(
        layer_outputs=layer_outputs,
        residuals=residuals,
        attn_logits=attn_logits,
        output=x,
        input_embeddings=input_embeddings,
    )


@chex.dataclass
class CompiledTransformerModelOutput:
  transformer_output: TransformerOutput
  unembedded_output: jax.Array  # [B, T]


@dataclasses.dataclass
class CompiledTransformerModel(hk.Module):
  """A transformer model with one-hot embeddings."""
  transformer: Transformer
  token_embed: CallableHaikuModule
  position_embed: CallableHaikuModule
  unembed: CallableHaikuModule
  use_unembed_argmax: bool
  pad_token: Optional[int] = None

  def embed(self, tokens: jax.Array) -> jax.Array:
    token_embeddings = self.token_embed(tokens)
    positional_embeddings = self.position_embed(jnp.indices(tokens.shape)[-1])
    return token_embeddings + positional_embeddings  # [B, T, D]

  def __call__(
      self,
      tokens: jax.Array,
      use_dropout: bool = True,
  ) -> CompiledTransformerModelOutput:
    """Embed tokens, pass through model, and unembed output."""
    if self.pad_token is None:
      input_mask = jnp.ones_like(tokens)
    else:
      input_mask = (tokens != self.pad_token)
    input_embeddings = self.embed(tokens)

    transformer_output = self.transformer(
        input_embeddings,
        input_mask,
        use_dropout=use_dropout,
    )
    return CompiledTransformerModelOutput(
        transformer_output=transformer_output,
        unembedded_output=self.unembed(
            transformer_output.output,
            use_unembed_argmax=self.use_unembed_argmax,
        ),
    )
