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
"""SelectorWidth component consisting of an attention head and an MLP."""

from typing import Iterable
from tracr.craft import bases
from tracr.craft import transformers
from tracr.craft import vectorspace_fns
from tracr.craft.chamber import categorical_attn
from tracr.craft.chamber import numerical_mlp


def selector_width(query_space: bases.VectorSpaceWithBasis, key_space:
    bases.VectorSpaceWithBasis, output_space: bases.VectorSpaceWithBasis,
    bos_space: bases.VectorSpaceWithBasis, one_space: bases.
    VectorSpaceWithBasis, attn_fn: categorical_attn.QueryKeyToAttnLogit,
    out_value_set: Iterable[float], categorical_output: bool, causal: bool=
    False, softmax_coldness: float=100.0, mlp_large_number: float=100.0,
    label: str='') ->transformers.SeriesWithResiduals:
    """Returns a craft block implementing RASP's SelectorWidth primitive.

  The block consists of one attention head and one MLP.

  The attention head implements the attention pattern (attn_fn or key=bos) and
  aggregates the bos dimension over this pattern. The output of this will be
  1/(d+1) in every position, where d is the "width" of the attention pattern,
  i.e. the number of 1s in a row.

  The MLP then computes d from the previous output in all positions except for
  the first BOS position. In the BOS position the MLP removes the output of the
  attention head, to ensure it only contains the encoding of the BOS token
  which is expected by all other model components.

  Args:
    query_space: Vector space containing (categorical) query input.
    key_space: Vector space containing (categorical) key input.
    output_space: Vector space which will contain (numerical or categorical)
      output.
    bos_space: 1-d space used to identify the beginning of sequence token.
    one_space: Auxiliary 1-d vector space that must contain 1 in the input.
    attn_fn: A selector function f(query, key) operating on the query/key basis
      directions that defines the attention pattern to compute the width of.
    out_value_set: Set of possible output values of this SelectorWidth.
    categorical_output: If True, encode the output as a categorical variable.
    causal: If True, use masked attention.
    softmax_coldness: The inverse temperature of the softmax. Default value is
      high which makes the attention close to a hard maximum.
    mlp_large_number: A larger number makes the MLP more accurate.
    label: A name for this block, used to label auxiliary dimensions.
  """
    # Create the attention head that uses attn_fn and aggregates bos dimension.
    # Keys are from bos_space so we attend to BOS tokens.
    attn_head = categorical_attn.make_dense_attention_head(
        query_space=query_space,
        key_space=bos_space,
        output_space=output_space,
        attn_fn=attn_fn,
        causal=causal,
        softmax_coldness=softmax_coldness,
        label=label)

    # Create the MLP that computes width from attention output.
    # Attention output is 1/(d+1), so width d = 1/x - 1 = (1-x)/x
    # We use a numerical MLP to compute this transformation.
    # For the first position (BOS), we output 0 to keep only the BOS encoding.
    mlp = numerical_mlp.make_numerical_mlp(
        input_space=output_space,
        output_space=output_space,
        one_space=one_space,
        fn=lambda x: vectorspace_fns.Aggregate(
            output_space=output_space,
            out_value_set=out_value_set,
            categorical_output=categorical_output,
            mlp_large_number=mlp_large_number,
            label=label)(
                [(1 - x) / x if i > 0 else 0.0  # BOS position gets 0
                 for i, x in enumerate(x)]),
        label=label)

    return transformers.SeriesWithResiduals(attn_head, mlp)
