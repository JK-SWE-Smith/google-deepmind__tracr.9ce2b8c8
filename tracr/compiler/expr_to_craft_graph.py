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
"""Add craft model blocks to graph of RASPExpr."""

from typing import Any, Callable, Optional

import networkx as nx
from tracr.compiler import nodes
from tracr.craft import bases
from tracr.craft.chamber import categorical_attn
from tracr.craft.chamber import categorical_mlp
from tracr.craft.chamber import numerical_mlp
from tracr.craft.chamber import selector_width
from tracr.rasp import rasp


def _transform_fun_to_basis_fun(
    fun: Callable[..., Any],
    output_direction_name: Optional[str] = None) -> Callable[..., Any]:
  """Transforms a function acting on values into one acting on directions."""

  def bases_fun(*args):
    values = [d.value for d in args]
    result = fun(*values)
    if output_direction_name:
      return bases.BasisDirection(output_direction_name, result)
    return result

  return bases_fun


def _check_selector_expression(expr, graph):
    """Check graph structure and encodings for an aggregate or selector width."""
    # Extract selector from expression
    if isinstance(expr, rasp.Aggregate):
        sel_expr = expr.selector
    elif isinstance(expr, rasp.SelectorWidth):
        sel_expr = expr.selector
    else:
        raise TypeError(f"Expected Aggregate or SelectorWidth, got {type(expr)}")

    if not isinstance(sel_expr, rasp.Select):
        raise TypeError("Compiling composite Selectors is not supported. "
                        f"Got a {sel_expr}.")

    # Get the nodes for queries and keys
    queries = graph.nodes[sel_expr.queries.label]
    keys = graph.nodes[sel_expr.keys.label]

    # Check graph structure: queries and keys should be predecessors
    if sel_expr.queries.label not in graph.predecessors(expr.label):
        raise ValueError(
            f"Queries node {sel_expr.queries.label} is not a predecessor "
            f"of node {expr.label}")
    if sel_expr.keys.label not in graph.predecessors(expr.label):
        raise ValueError(
            f"Keys node {sel_expr.keys.label} is not a predecessor "
            f"of node {expr.label}")

    # Check encoding compatibility between queries and keys
    queries_encoding = rasp.get_encoding(sel_expr.queries)
    keys_encoding = rasp.get_encoding(sel_expr.keys)

    if queries_encoding != keys_encoding:
        raise NotImplementedError(
            f"Selector queries and keys must have the same encoding. "
            f"Got queries encoding: {queries_encoding}, "
            f"keys encoding: {keys_encoding}.")


def add_craft_components_to_rasp_graph(
    graph: nx.DiGraph,
    bos_dir: bases.BasisDirection = bases.BasisDirection("tokens", "bos"),
    one_dir: bases.BasisDirection = bases.BasisDirection("one"),
    causal: bool = False,
    mlp_exactness: float = 100,
) -> None:
  """Translates expressions to craft blocks and attaches them to the graph.

  Sets the `MODEL_BLOCK` attribute for all nodes in `graph`.

  Args:
    graph: RASP graph with  `VALUE_SET` but not `MODEL_BLOCK` attributes.
    bos_dir: Basis direction representing beginning of sequence (bos) token.
    one_dir: Auxiliary basis direction that must contain 1.
    causal: If True, marks attention blocks as causal.
    mlp_exactness: Controls the approximation of the MLP layers.

  Raises:
    ValueError: On invalid input (if `MODEL_BLOCK` is set already, or
      `VALUE_SET` is not set already)
    NotImplementedError: If the graph contains an unsupported expression.
  """
  one_space = bases.VectorSpaceWithBasis([one_dir])
