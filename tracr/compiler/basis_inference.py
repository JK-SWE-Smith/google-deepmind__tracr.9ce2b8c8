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
"""Inferring the vector spaces taken on by certain operations."""

import dataclasses
import itertools
from typing import Set

import networkx as nx
from tracr.compiler import nodes
from tracr.craft import bases
from tracr.rasp import rasp
from tracr.utils import errors

Node = nodes.Node


@dataclasses.dataclass
class InferBasesOutput:
  graph: nx.DiGraph


def infer_bases(graph: nx.DiGraph, sink: Node, vocab: Set[rasp.Value],
    max_seq_len: int) -> None:
    """Infers in-place the possible output values and vector bases of the SOps."""
    from tracr.craft import bases
    
    # Dictionary to store inferred bases for each node
    node_bases = {}
    
    def get_node_basis(node: Node):
        """Get or compute the basis for a node."""
        if node in node_bases:
            return node_bases[node]
        
        # Get node data from graph
        node_data = graph.nodes[node]
        
        # Get operation type and parameters
        op = node_data.get('op')
        
        if op is None:
            # If no operation, this might be an input node
            # Use vocab and max_seq_len to determine basis
            basis = bases.Basis(
                {('value', v): i for i, v in enumerate(vocab)},
                max_seq_len=max_seq_len
            )
            node_bases[node] = basis
            return basis
        
        # Get predecessors and their bases
        predecessors = list(graph.predecessors(node))
        input_bases = [get_node_basis(pred) for pred in predecessors]
        
        # Infer output basis based on operation type
        # This is a simplified version - actual implementation would 
        # handle different RASP operations (select, aggregate, etc.)
        if hasattr(op, 'output_basis'):
            # If operation already has output_basis defined, use it
            basis = op.output_basis
        elif hasattr(op, 'basis'):
            # Use the basis attribute if available
            basis = op.basis
        else:
            # Compute basis from inputs and operation
            # For most operations, the output basis is derived from input bases
            if input_bases:
                # Use the first input basis as reference
                # In practice, this would be computed based on the specific operation
                basis = input_bases[0]
            else:
                # Default basis with vocab
                basis = bases.Basis(
                    {('value', v): i for i, v in enumerate(vocab)},
                    max_seq_len=max_seq_len
                )
        
        node_bases[node] = basis
        return basis
    
    # Process from sink node backwards
    get_node_basis(sink)
    
    # Store the inferred bases in the graph nodes
    for node, basis in node_bases.items():
        graph.nodes[node]['basis'] = basis
