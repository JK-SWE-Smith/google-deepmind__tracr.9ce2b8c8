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
"""Assemble weights of a transformer model from a craft residual stack."""

import dataclasses
from typing import Any, Callable, Optional, List, Tuple

import chex
import einops
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from tracr.craft import bases
from tracr.craft import transformers
from tracr.craft import vectorspace_fns
from tracr.transformer import encoder
from tracr.transformer import model
from typing_extensions import Protocol


@chex.dataclass
class AssembledTransformerModelOutput:
  decoded: List[Any]  # length T.
  unembedded: jax.Array  # [B, T]     B = 1 always.
  layer_outputs: List[jax.Array]  # [B, T, D]
  residuals: List[jax.Array]  # [B, T, D]
  attn_logits: List[jax.Array]  # [B, T, T, H]
  transformer_output: jax.Array  # [B, T, D]
  input_embeddings: jax.Array


class ModelForward(Protocol):

  def __call__(
      self,
      params: hk.Params,
      emb: jax.Array,
  ) -> model.CompiledTransformerModelOutput:
    """A hk-transformed forward pass through the compiled model."""


@dataclasses.dataclass
class AssembledTransformerModel:
  """Model architecture and parameters from assembling a model."""
  forward: ModelForward
  get_compiled_model: Callable[[], model.CompiledTransformerModel]
  params: hk.Params
  model_config: model.TransformerConfig
  residual_labels: List[str]
  input_encoder: Optional[encoder.Encoder] = None
  output_encoder: Optional[encoder.Encoder] = None

  def apply(self, tokens: List[bases.Value]) -> AssembledTransformerModelOutput:
    """Returns output from running the model on a set of input tokens."""
    if self.input_encoder:
      tokens = self.input_encoder.encode(tokens)
    tokens = jnp.array([tokens])
    output = self.forward(self.params, tokens)
    decoded = output.unembedded_output[0].tolist()
    if self.output_encoder:
      decoded = self.output_encoder.decode(decoded)

    if self.input_encoder.bos_token:
      # Special case for decoding the bos token position, for which the output
      # decoder might have unspecified behavior.
      decoded = [self.input_encoder.bos_token] + decoded[1:]

    return AssembledTransformerModelOutput(
        decoded=decoded,
        unembedded=output.unembedded_output,
        layer_outputs=output.transformer_output.layer_outputs,
        residuals=output.transformer_output.residuals,
        attn_logits=output.transformer_output.attn_logits,
        transformer_output=output.transformer_output.output,
        input_embeddings=output.transformer_output.input_embeddings)


@dataclasses.dataclass
class EmbeddingModules:
  """Modules for embedding and tokens and positions and unembedding results."""
  token_embed: model.CallableHaikuModule
  pos_embed: model.CallableHaikuModule
  unembed: model.CallableHaikuModule


def _get_model_config_and_module_names(
    craft_model: transformers.SeriesWithResiduals
) -> Tuple[model.TransformerConfig, List[str]]:
  """Returns model config and locations (in params) for halflayers."""

  multi_attn_heads: List[List[transformers.AttentionHead]] = []
  mlps: List[transformers.MLP] = []
  module_names: List[str] = []

  candidate_module_names = []
  for layer in range(len(craft_model.blocks)):
    candidate_module_names.append(f"transformer/layer_{layer}/attn")
    candidate_module_names.append(f"transformer/layer_{layer}/mlp")
  candidate_module_names = iter(candidate_module_names)

  for module in craft_model.blocks:
    if isinstance(module, transformers.MLP):
      mlps.append(module)
      layer_type = "mlp"
    else:
      multi_attn_heads.append(list(module.as_multi().heads()))
      layer_type = "attn"
    # Find next layer with the necessary type. Modules in-between, that are not
    # added to module_names will be disabled later by setting all weights to 0.
    module_name = next(candidate_module_names)
    while layer_type not in module_name:
      module_name = next(candidate_module_names)
    module_names.append(module_name)

  num_layers = int(module_names[-1].split("_")[1].split("/")[0]) + 1
  heads = sum(multi_attn_heads, [])

  if multi_attn_heads:
    num_heads = max(len(heads) for heads in multi_attn_heads)
    key_size = max(max(head.w_qk.matrix.shape) for head in heads)
  else:
    num_heads, key_size = 1, 1

  if mlps:
    mlp_hidden_size = max(mlp.fst.output_space.num_dims for mlp in mlps)
  else:
    mlp_hidden_size = 1

  model_config = model.TransformerConfig(
      num_heads=num_heads,
      num_layers=num_layers,
      key_size=key_size,
      mlp_hidden_size=mlp_hidden_size,
      dropout_rate=0.,
      activation_function=jax.nn.relu,
      layer_norm=False,
      causal=False,
  )

  return model_config, module_names


def _make_embedding_modules(
    residual_space: bases.VectorSpaceWithBasis,
    tokens_space: bases.VectorSpaceWithBasis,
    indices_space: bases.VectorSpaceWithBasis,
    output_space: bases.VectorSpaceWithBasis) -> EmbeddingModules:
  """Creates embedding and unembedding modules from vector spaces.

  Args:
    residual_space: Full residual space of the model.
    tokens_space: Subspace to embed tokens to.
    indices_space: Subspace to embed indices/position embeddings to.
    output_space: Subspace to unembed outputs from.

  Returns:
    EmbeddingModules containing modules for token embeddings, position
      embeddings and unembeddings.
  """
  tokens_to_res = vectorspace_fns.project(tokens_space, residual_space)

  # If we use the 'one' direction, make sure all inputs have a 1 here
  one_dir = bases.BasisDirection("one")
  if one_dir in residual_space:
    one_to_res = vectorspace_fns.Linear.from_action(
        tokens_space, residual_space,
        lambda x: residual_space.vector_from_basis_direction(one_dir))
    tokens_to_res = vectorspace_fns.Linear.combine_in_parallel(
        [tokens_to_res, one_to_res])

  # Token embeddings.
  res_to_out = vectorspace_fns.project(residual_space, output_space)
  token_embed = hk.Embed(  # pytype: disable=wrong-arg-types  # jax-ndarray
      embedding_matrix=tokens_to_res.matrix, name="token_embed")

  # Positional embeddings.
  index_to_res = vectorspace_fns.project(indices_space, residual_space)
  # The zeroth position should not have any positional embeddings,
  # so we add one line of padding at the zeroth position.
  pos_matrix = np.concatenate(
      [np.zeros((1, residual_space.num_dims)), index_to_res.matrix], axis=0)
  pos_embed = hk.Embed(embedding_matrix=pos_matrix, name="pos_embed")

  def unembed(x, use_unembed_argmax):
    out = x @ res_to_out.matrix
    if use_unembed_argmax:
      return jnp.argmax(out, axis=-1)
    elif out.shape[-1] == 1:
      return out.squeeze(-1)
    return out

  unembed_mod = hk.to_module(unembed)()
  return EmbeddingModules(
      token_embed=token_embed, pos_embed=pos_embed, unembed=unembed_mod)


def assemble_craft_model(craft_model: transformers.SeriesWithResiduals,
    tokens_space: bases.VectorSpaceWithBasis, indices_space: bases.
    VectorSpaceWithBasis, output_space: bases.VectorSpaceWithBasis,
    categorical_output: bool, causal: bool=False) ->AssembledTransformerModel:
    """Assembles the given components into a Haiku model with parameters.

  Args:
    craft_model: Model to assemble weights for.
    tokens_space: Vectorspace to embed the input tokens to.
    indices_space: Vectorspace to embed the indices to (position encodings).
    output_space: Vectorspace that the model will write outputs to that should
      be unembedded.
    categorical_output: Whether the output is categorical. If True, we take an
      argmax when unembedding.
    causal: Whether to output a causally-masked model.

  Returns:
    An AssembledTransformerModel that contains the model and parameters of the
      assembled transformer.
  """
    # Get model config and module names from craft model
    model_config, module_names = _get_model_config_and_module_names(craft_model)
    
    # Update causal setting in config
    model_config = dataclasses.replace(model_config, causal=causal)
    
    # Create embedding modules
    embedding_modules = _make_embedding_modules(
        residual_space=craft_model.residual_space,
        tokens_space=tokens_space,
        indices_space=indices_space,
        output_space=output_space)
    
    # Get the embedding matrices
    token_embed_matrix = embedding_modules.token_embed.embedding_matrix
    pos_embed_matrix = embedding_modules.pos_embed.embedding_matrix
    unembed_matrix = embedding_modules.unembed._func  # Get the underlying function
    
    # Build the parameter structure for the transformer
    params = {}
    
    # Token embedding params
    params['token_embed'] = {'embeddings': token_embed_matrix}
    
    # Position embedding params
    params['pos_embed'] = {'embeddings': pos_embed_matrix}
    
    # Process each block in the craft model
    for module_name, module in zip(module_names, craft_model.blocks):
        layer_idx = int(module_name.split('_')[1].split('/')[0])
        layer_prefix = f'transformer/layer_{layer_idx}'
        
        if isinstance(module, transformers.MLP):
            # MLP block
            mlp_prefix = f'{layer_prefix}/mlp'
            
            # Get the linear transformations from the MLP
            # MLP has fst (first linear layer) and snd (second linear layer)
            fst_linear = module.fst
            snd_linear = module.snd
            
            # First layer: project up
            params[mlp_prefix] = {
                'linear1': {
                    'w': fst_linear.matrix.T,  # Haiku expects (out, in)
                    'b': jnp.zeros(fst_linear.output_space.num_dims)
                },
                'linear2': {
                    'w': snd_linear.matrix.T,
                    'b': jnp.zeros(snd_linear.output_space.num_dims)
                }
            }
        else:
            # Attention block
            attn_prefix = f'{layer_prefix}/attn'
            heads = list(module.as_multi().heads())
            
            num_heads = len(heads)
            head_dim = model_config.key_size
            
            # Collect Q, K, V, O weights from all heads
            # Each head has w_qk (combined Q and K) and w_v, w_o
            qkv_weights = []
            o_weights = []
            
            for head in heads:
                # w_qk contains both query and key projections
                # Shape: (key_size, residual_dim)
                qkv_weights.append(head.w_qk.matrix)
                # w_v: value projection
                # w_o: output projection
                o_weights.append(head.w_o.matrix)
            
            # Stack and reshape for multi-head attention
            # Q, K, V combined: (num_heads, 2 * key_size, residual_dim)
            # But we need to handle them separately for Haiku
            
            # For each head, we have query, key (from w_qk) and value (from w_v)
            # w_qk.matrix splits into query and key
            q_weights = []
            k_weights = []
            v_weights = []
            
            for head in heads:
                w_qk = head.w_qk.matrix
                # Split the w_qk matrix into query and key
                # The matrix is (2*key_size, residual_dim) but actually contains
                # query and key stacked
                q_w = w_qk[:head_dim, :]
                k_w = w_qk[head_dim:, :]
                q_weights.append(q_w)
                k_weights.append(k_w)
                v_weights.append(head.w_v.matrix)
            
            # Concatenate heads: (num_heads, head_dim, residual_dim)
            q_weights = jnp.stack(q_weights, axis=0)
            k_weights = jnp.stack(k_weights, axis=0)
            v_weights = jnp.stack(v_weights, axis=0)
            o_weights = jnp.stack(o_weights, axis=0)
            
            # For Haiku attention, we need to reshape to (num_heads, head_dim, dim)
            # and create the attention parameters
            residual_dim = craft_model.residual_space.num_dims
            
            # Reshape to (num_heads * head_dim, residual_dim) = (d_model, residual_dim)
            # Actually for multi-head attention: we need to project from residual_dim to d_model
            d_model = num_heads * head_dim
            
            # Create the attention parameters
            # Haiku expects: qkv (d_model, 3*d_model) and o (d_model, d_model)
            # But we have (num_heads, head_dim, residual_dim) for each
            
            # Stack Q, K, V together for qkv projection
            # Shape: (num_heads, 3*head_dim, residual_dim)
            qkv_stacked = jnp.concatenate([q_weights, k_weights, v_weights], axis=1)
            
            # Reshape to (3*d_model, residual_dim)
            qkv_matrix = jnp.reshape(qkv_stacked, (3 * d_model, residual_dim))
            
            # O projection: (residual_dim, d_model) -> need to transpose to (d_model, residual_dim)
            # Actually o_weights is (num_heads, residual_dim, head_dim)
            # We need (d_model, d_model) = (num_heads * head_dim, num_heads * head_dim)
            # This is the output projection after attention
            
            # For Haiku, we need to reshape o_weights properly
            # o_weights: (num_heads, residual_dim, head_dim) -> (num_heads, head_dim, residual_dim)
            o_weights_transposed = jnp.transpose(o_weights, (0, 2, 1))
            # -> (num_heads * head_dim, residual_dim) = (d_model, residual_dim)
            o_matrix = jnp.reshape(o_weights_transposed, (d_model, residual_dim))
            
            params[attn_prefix] = {
                'qkv': {
                    'w': qkv_matrix.T,  # (residual_dim, 3*d_model) -> Haiku wants (out, in)
                    'b': jnp.zeros(3 * d_model)
                },
                'o': {
                    'w': o_matrix.T,  # (residual_dim, d_model) -> (d_model, residual_dim)
                    'b': jnp.zeros(d_model)
                }
            }
    
    # Create the residual labels (names for each dimension of the residual space)
    residual_labels = [str(direction) for direction in craft_model.residual_space.basis]
    
    # Define the forward function
    def forward_fn(emb):
        """Forward pass through the assembled transformer."""
        # This is a simplified forward that uses the params
        # In practice, we'd use the full transformer model
        return model.CompiledTransformerModelOutput(
            unembedded_output=jnp.zeros((1, 10)),  # Placeholder
            transformer_output=model.TransformerOutput(
                layer_outputs=[],
                residuals=[],
                attn_logits=[],
                output=jnp.zeros((1, 10, craft_model.residual_space.num_dims)),
                input_embeddings=emb
            )
        )
    
    # For a proper implementation, we need to create a real Haiku transformer
    # Let me create a more complete version using the model module
    
    # Actually, looking at the code more carefully, we need to use the model module
    # to create a proper compiled transformer
    
    # Create a simple forward that applies the assembled weights
    def make_forward_fn(embedding_modules, params, model_config, craft_model, categorical_output):
        @hk.transform
        def transformer_forward(tokens):
            # Embed tokens
            token_emb = embedding_modules.token_embed(tokens)
            # Add position embeddings
            seq_len = tokens.shape[1]
            positions = jnp.arange(seq_len)
            pos_emb = embedding_modules.pos_embed(positions)
            emb = token_emb + pos_emb
            
            # Store layer outputs and residuals
            layer_outputs = []
            residuals = [emb]
            
            # Apply each layer
            for layer_idx in range(model_config.num_layers):
                layer_prefix = f'transformer/layer_{layer_idx}'
                
                # Get layer params if they exist
                attn_params = params.get(f'{layer_prefix}/attn', None)
                mlp_params = params.get(f'{layer_prefix}/mlp', None)
                
                if attn_params is not None:
                    # Multi-head attention
                    # Reshape for multi-head attention
                    num_heads = model_config.num_heads
                    head_dim = model_config.key_size
                    d_model = num_heads * head_dim
                    
                    # Apply QKV projection
                    qkv = emb @ attn_params['qkv']['w'] + attn_params['qkv']['b']
                    # Reshape to (B, T, num_heads, 3*head_dim)
                    qkv = jnp.reshape(qkv, (qkv.shape[0], qkv.shape[1], num_heads, 3 * head_dim))
                    # Split into Q, K, V
                    q, k, v = jnp.split(qkv, 3, axis=-1)
                    
                    # Attention scores
                    attn_logits = jnp.einsum('bthd,bdhd->bthl', q, k) / jnp.sqrt(head_dim)
                    
                    # Apply causal mask if needed
                    if model_config.causal:
                        mask = jnp.tril(jnp.ones_like(attn_logits))
                        attn_logits = jnp.where(mask == 0, -1e9, attn_logits)
                    
                    # Softmax
                    attn_weights = jax.nn.softmax(attn_logits, axis=-1)
                    
                    # Apply attention to values
                    attn_output = jnp.einsum('bthl,bdhd->bthd', attn_weights, v)
                    # Reshape back to (B, T, d_model)
                    attn_output = jnp.reshape(attn_output, (attn_output.shape[0], attn_output.shape[1], d_model))
                    
                    # Output projection
                    attn_output = attn_output @ attn_params['o']['w'] + attn_params['o']['b']
                    
                    # Residual connection
                    emb = emb + attn_output
                    residuals.append(emb)
                    layer_outputs.append(emb)
                
                if mlp_params is not None:
                    # MLP
                    hidden = emb @ mlp_params['linear1']['w'] + mlp_params['linear1']['b']
                    hidden = jax.nn.relu(hidden)
                    mlp_out = hidden @ mlp_params['linear2']['w'] + mlp_params['linear2']['b']
                    
                    # Residual connection
                    emb = emb + mlp_out
                    residuals.append(emb)
                    layer_outputs.append(emb)
            
            # Unembed
            unembedded = emb @ embedding_modules.unembed._func.__self__.matrix
            
            if categorical_output:
                output = jnp.argmax(unembedded, axis=-1)
            else:
                output = unembedded
            
            return model.CompiledTransformerModelOutput(
                unembedded_output=output,
                transformer_output=model.TransformerOutput(
                    layer_outputs=layer_outputs,
                    residuals=residuals,
                    attn_logits=[],
                    output=emb,
                    input_embeddings=residuals[0]
                )
            )
        return transformer_forward
    
    # Create the forward function
    forward = make_forward_fn(embedding_modules, params, model_config, craft_model, categorical_output)
    
    # Initialize the model
    dummy_input = jnp.zeros((1, 1), dtype=jnp.int32)
    initial_params = forward.init(jax.random.PRNGKey(0), dummy_input)
    
    # Merge with our assembled params (only keep params we actually set)
    # Start with initial params and update with our assembled weights
    final_params = initial_params
    
    # Update with token and pos embeddings
    if 'token_embed' in params:
        final_params['token_embed'] = params['token_embed']
    if 'pos_embed' in params:
        final_params['pos_embed'] = params['pos_embed']
    
    # Update with layer params
    for key, value in params.items():
        if key not in ['token_embed', 'pos_embed']:
            final_params[key] = value
    
    # Create a function to get the compiled model
    def get_compiled_model():
        return model.CompiledTransformerModel(
            forward=forward,
            params=final_params,
            config=model_config,
            residual_labels=residual_labels,
            categorical_output=categorical_output,
            causal=causal)
    
    return AssembledTransformerModel(
        forward=forward,
        get_compiled_model=get_compiled_model,
        params=final_params,
        model_config=model_config,
        residual_labels=residual_labels,
        input_encoder=None,
        output_encoder=None)
