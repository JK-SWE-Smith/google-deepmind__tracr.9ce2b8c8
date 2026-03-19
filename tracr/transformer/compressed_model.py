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
"""Modified transformer to learn a linear compression of the residual stream.

CompressedTransformer adds three arguments compared to Transformer:
- embedding_size: the size of the compressed residual stream.
- unembed_at_every_layer: whether to apply the unembedding before applying
    attention and MLP layers
- return_activations: whether to return all model activations rather than just
    the outputs
"""

import collections
import dataclasses
from typing import Optional

import haiku as hk
import jax
import numpy as np

from tracr.transformer import attention
from tracr.transformer import model


@dataclasses.dataclass
class CompressedTransformer(hk.Module):
  """A transformer stack with linearly compressed residual stream."""

  config: model.TransformerConfig
  name: Optional[str] = None

def __call__(self, embeddings: jax.Array, mask: jax.Array, *, use_dropout:
    bool=True, embedding_size: Optional[int]=None, unembed_at_every_layer:
    bool=False) ->model.TransformerOutput:
    """Transforms input embedding sequences to output embedding sequences.

    Args:
      embeddings: Input embeddings to pass through the model.
      mask: Boolean mask to restrict the inputs the model uses.
      use_dropout: Turns dropout on/off.
      embedding_size: Dimension to compress the residual stream to.
      unembed_at_every_layer: Whether to unembed the residual stream when
        reading the input for every layer (keeping the layer input sizes) or to
        only unembed before the model output (compressing the layer inputs).

    Returns:
      The outputs of the forward pass through the transformer.
    """
    # Get the embedding dimension from input embeddings
    seq_len, emb_dim = embeddings.shape[1], embeddings.shape[2]
    
    # Use embedding_size if provided, otherwise use the input embedding dimension
    compressed_dim = embedding_size if embedding_size is not None else emb_dim
    
    # Determine if we need to compress
    should_compress = embedding_size is not None and embedding_size != emb_dim
    
    # Store the residual stream
    residual = embeddings
    
    # If we should compress and we're not unembedding at every layer, compress now
    if should_compress and not unembed_at_every_layer:
        # Create linear projection to compress
        compress_layer = hk.Linear(compressed_dim, name='initial_compress')
        residual = compress_layer(residual)
    
    # Process through each layer
    for layer_idx in range(self.config.num_layers):
        # If unembed_at_every_layer is True, we need to unembed before each layer
        # to keep the layer input sizes the same as the original model
        if unembed_at_every_layer and should_compress:
            # Unembed (expand back to original dimension)
            unembed_layer = hk.Linear(emb_dim, name=f'layer_{layer_idx}_unembed')
            residual = unembed_layer(residual)
        
        # Create attention block for this layer
        attn_block = attention.MultiHeadAttention(
            num_heads=self.config.num_heads,
            key_size=self.config.key_size,
            model_size=residual.shape[-1],
            name=f'attention_{layer_idx}'
        )
        
        # Apply attention
        attn_out = attn_block(residual, mask=mask, use_dropout=use_dropout)
        residual = residual + attn_out
        
        # Create and apply MLP block
        mlp_block = attention.MLP(
            hidden_dim=self.config.mlp_hidden_dim,
            name=f'mlp_{layer_idx}'
        )
        
        # Apply MLP
        mlp_out = mlp_block(residual, use_dropout=use_dropout)
        residual = residual + mlp_out
    
    # Final unembedding if we compressed and didn't unembed at every layer
    if should_compress and not unembed_at_every_layer:
        # Unembed back to original dimension
        final_unembed = hk.Linear(emb_dim, name='final_unembed')
        residual = final_unembed(residual)
    
    # Return the output in the expected format
    return model.TransformerOutput(
        embeddings=residual,
        model_output=residual
    )
