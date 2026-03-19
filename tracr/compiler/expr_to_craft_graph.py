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


def _transform_fun_to_basis_fun(fun: Callable[..., Any],
    output_direction_name: Optional[str]=None) ->Callable[..., Any]:
    """Transforms a function acting on values into one acting on directions."""
    def transformed_fun(*args):
        # The function is being used with BasisDirection arguments
        # We need to extract the value from each BasisDirection and apply the function
        # For predicate functions (returning bool), we check if the basis directions match
        # For value functions, we apply the function to the values
        
        # Extract values from basis directions if they are BasisDirection objects
        extracted_args = []
        for arg in args:
            if isinstance(arg, bases.BasisDirection):
                # For basis directions, we use the direction itself as the identity
                # The function will be applied to check if directions match
                extracted_args.append(arg)
            else:
                extracted_args.append(arg)
        
        # If all arguments are BasisDirection objects, we need to handle specially
        # For predicate functions used in attention, we check if the predicate
        # holds when applied to the basis direction values
        if len(extracted_args) == 2:
            arg1, arg2 = extracted_args
            if isinstance(arg1, bases.BasisDirection) and isinstance(arg2, bases.BasisDirection):
                # For binary predicates (like equality), check if the directions match
                # This is used in attention to determine which key-value pairs to attend to
                if arg1 == arg2:
                    # The basis directions match, so the predicate is true
                    return fun(arg1, arg2)
                else:
                    # Try to evaluate the predicate on the direction values
                    try:
                        return fun(arg1, arg2)
                    except:
                        return False
        
        # For other cases, try to apply the function directly
        try:
            return fun(*extracted_args)
        except:
            # If direct application fails, try extracting values
            values = []
            for arg in extracted_args:
                if hasattr(arg, 'value'):
                    values.append(arg.value)
                else:
                    values.append(arg)
            return fun(*values)
    
    return transformed_fun


def _check_selector_expression(expr, graph):
  """Check graph structure and encodings for an aggregate or selector width."""
  sel_expr = expr.selector

  # Check graph structure
  assert sel_expr.label in graph.predecessors(expr.label)
  assert sel_expr.keys.label in graph.predecessors(sel_expr.label)
  assert sel_expr.queries.label in graph.predecessors(sel_expr.label)

  if (not rasp.is_categorical(sel_expr.queries) or
      not rasp.is_categorical(sel_expr.keys)):
    raise NotImplementedError("Selector keys and queries must be categorical.")


def add_craft_components_to_rasp_graph(graph: nx.DiGraph, bos_dir: bases.
    BasisDirection=bases.BasisDirection('tokens', 'bos'), one_dir: bases.
    BasisDirection=bases.BasisDirection('one'), causal: bool=False,
    mlp_exactness: float=100) ->None:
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
    # Validate graph has VALUE_SET but not MODEL_BLOCK
    for node in graph.nodes:
        if nodes.MODEL_BLOCK in graph.nodes[node]:
            raise ValueError(f"Node {node} already has MODEL_BLOCK set.")
        if nodes.VALUE_SET not in graph.nodes[node]:
            raise ValueError(f"Node {node} does not have VALUE_SET set.")

    # Process nodes in topological order to handle dependencies
    for node in nx.topological_sort(graph):
        expr = graph.nodes[node][nodes.EXPR]
        value_set = graph.nodes[node][nodes.VALUE_SET]

        # Handle different expression types
        if isinstance(expr, rasp.Selector):
            # Selector expression - create categorical attention block
            _check_selector_expression(expr, graph)
            
            # Get predecessor nodes for keys, queries, and values
            sel = expr
            keys_node = graph.nodes[sel.keys.label]
            queries_node = graph.nodes[sel.queries.label]
            values_node = graph.nodes[sel.label]
            
            # Get the value set from the values expression
            values_value_set = values_node[nodes.VALUE_SET]
            
            # Create categorical attention block
            model_block = categorical_attn.CategoricalAttention(
                queries_direction=queries_node[nodes.VALUE_SET],
                keys_direction=keys_node[nodes.VALUE_SET],
                values_direction=values_value_set,
                output_direction=value_set,
                bos_direction=bos_dir,
                causal=causal)
            graph.nodes[node][nodes.MODEL_BLOCK] = model_block

        elif isinstance(expr, rasp.Aggregate):
            # Aggregate expression - uses selector width
            sel_expr = expr.selector
            _check_selector_expression(sel_expr, graph)
            
            # Get the output basis
            output_basis = value_set
            
            # Create selector width block
            model_block = selector_width.SelectorWidth(
                output_basis=output_basis,
                bos_direction=bos_dir)
            graph.nodes[node][nodes.MODEL_BLOCK] = model_block

        elif isinstance(expr, (rasp.Map, rasp.SMap)):
            # Map or SMap expression - use MLP
            if rasp.is_categorical(expr):
                # Categorical map
                fun = _transform_fun_to_basis_fun(
                    expr.fun, output_direction_name=value_set.basis[0].name)
                model_block = categorical_mlp.CategoricalMLP(
                    fun=fun,
                    output_basis=value_set,
                    exactness=mlp_exactness)
            else:
                # Numerical map
                fun = _transform_fun_to_basis_fun(expr.fun)
                model_block = numerical_mlp.NumericalMLP(
                    fun=fun,
                    output_basis=value_set,
                    exactness=mlp_exactness)
            graph.nodes[node][nodes.MODEL_BLOCK] = model_block

        elif isinstance(expr, rasp.Linearize):
            # Linearize expression
            model_block = categorical_mlp.CategoricalMLP(
                fun=lambda x: x,
                output_basis=value_set,
                exactness=mlp_exactness)
            graph.nodes[node][nodes.MODEL_BLOCK] = model_block

        elif isinstance(expr, rasp.SequenceMap):
            # SequenceMap expression
            if rasp.is_categorical(expr):
                # For categorical sequence map
                model_block = categorical_mlp.CategoricalMLP(
                    fun=lambda *args: args[0] if args else None,
                    output_basis=value_set,
                    exactness=mlp_exactness)
            else:
                # For numerical sequence map
                model_block = numerical_mlp.NumericalMLP(
                    fun=lambda *args: args[0] if args else None,
                    output_basis=value_set,
                    exactness=mlp_exactness)
            graph.nodes[node][nodes.MODEL_BLOCK] = model_block

        elif isinstance(expr, rasp.Constant):
            # Constant expression - no model block needed, just pass through
            graph.nodes[node][nodes.MODEL_BLOCK] = None

        elif isinstance(expr, rasp.Nop):
            # Nop expression - no operation
            graph.nodes[node][nodes.MODEL_BLOCK] = None

        else:
            raise NotImplementedError(f"Unsupported expression type: {type(expr)}")
