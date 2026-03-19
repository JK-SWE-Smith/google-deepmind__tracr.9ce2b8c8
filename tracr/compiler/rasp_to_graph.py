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
"""Converting a RaspExpr to a graph."""

import dataclasses
import queue
from typing import List

import networkx as nx
from tracr.compiler import nodes
from tracr.rasp import rasp

Node = nodes.Node
NodeID = nodes.NodeID


@dataclasses.dataclass
class ExtractRaspGraphOutput:
  graph: nx.DiGraph
  sink: Node  # the program's output.
  sources: List[Node]  # the primitive S-Ops.


def extract_rasp_graph(tip: rasp.SOp) -> ExtractRaspGraphOutput:
    """Converts a RASP program into a graph representation."""
    graph = nx.DiGraph()
    
    # BFS/DFS to traverse all SOps in the program
    visited = set()
    to_visit = queue.Queue()
    to_visit.put(tip)
    
    # Keep track of all SOps to identify sources later
    all_sops = []
    
    while not to_visit.empty():
        sop = to_visit.get()
        
        if id(sop) in visited:
            continue
        visited.add(id(sop))
        all_sops.append(sop)
        
        # Add node for this SOp
        graph.add_node(id(sop), sop=sop)
        
        # Get the inputs of this SOp
        # SOps have different attributes depending on their type
        # We need to find all SOp inputs
        inputs = []
        
        # Check common attributes that SOps might have
        if hasattr(sop, 'selector') and isinstance(sop.selector, rasp.SOp):
            inputs.append(sop.selector)
        if hasattr(sop, 'map') and isinstance(sop.map, rasp.SOp):
            inputs.append(sop.map)
        if hasattr(sop, 'predicate') and isinstance(sop.predicate, rasp.SOp):
            inputs.append(sop.predicate)
        if hasattr(sop, 'key') and isinstance(sop.key, rasp.SOp):
            inputs.append(sop.key)
        if hasattr(sop, 'value') and isinstance(sop.value, rasp.SOp):
            inputs.append(sop.value)
        if hasattr(sop, 'input') and isinstance(sop.input, rasp.SOp):
            inputs.append(sop.input)
        if hasattr(sop, 'seq') and isinstance(sop.seq, rasp.SOp):
            inputs.append(sop.seq)
        if hasattr(sop, 'body') and isinstance(sop.body, rasp.SOp):
            inputs.append(sop.body)
        if hasattr(sop, 'op1') and isinstance(sop.op1, rasp.SOp):
            inputs.append(sop.op1)
        if hasattr(sop, 'op2') and isinstance(sop.op2, rasp.SOp):
            inputs.append(sop.op2)
        if hasattr(sop, 'sop') and isinstance(sop.sop, rasp.SOp):
            inputs.append(sop.sop)
            
        # Also check if it's a tuple of SOps (like for some composite ops)
        if hasattr(sop, '__dict__'):
            for attr_value in sop.__dict__.values():
                if isinstance(attr_value, rasp.SOp) and attr_value not in inputs:
                    inputs.append(attr_value)
        
        # Add edges and queue inputs for processing
        for inp in inputs:
            graph.add_edge(id(inp), id(sop))
            if id(inp) not in visited:
                to_visit.put(inp)
    
    # Identify sources (primitive SOps - SOps with no incoming edges)
    sources = [graph.nodes[n]['sop'] for n in graph.nodes if graph.in_degree(n) == 0]
    
    # The sink is the tip (the program's output)
    sink = tip
    
    return ExtractRaspGraphOutput(
        graph=graph,
        sink=sink,
        sources=sources
    )
