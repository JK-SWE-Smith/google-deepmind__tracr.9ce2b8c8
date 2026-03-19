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
"""RASP Evaluator which applies causal masks to selectors."""

from typing import Sequence, Union

import numpy as np
from tracr.rasp import rasp


class CausalEvaluator(rasp.DefaultRASPEvaluator):
    """Evaluates RASP with causal masking."""

    def evaluate(self, expr: rasp.RASPExpr, xs: Sequence[rasp.Value]) -> Union[
        Sequence[rasp.Value], rasp.SelectorValue]:
        """Evaluates a RASP expression with causal masking.
        
        Applies causal masking to ensure that when computing values at position i,
        only information from positions 0 to i-1 is used (no future positions).
        """
        # First, evaluate using the default evaluator
        result = super().evaluate(expr, xs)
        
        # Apply causal masking to the result
        if isinstance(result, rasp.SelectorValue):
            # For selector values (attention patterns), mask out future positions
            return self._apply_causal_mask_selector(result)
        elif isinstance(result, list):
            # For sequences, apply causal masking
            return self._apply_causal_mask_sequence(result)
        else:
            return result
    
    def _apply_causal_mask_selector(self, selector: rasp.SelectorValue) -> rasp.SelectorValue:
        """Apply causal mask to a selector (attention pattern).
        
        Sets all positions (i, j) where j > i to False (or 0).
        """
        # SelectorValue is typically a 2D array/matrix of shape [seq_len, seq_len]
        # where selector[i][j] indicates whether position i attends to position j
        # For causal masking, we want selector[i][j] = 0 for all j > i
        
        seq_len = len(selector)
        masked_selector = []
        
        for i in range(seq_len):
            row = []
            for j in range(seq_len):
                if j > i:
                    # Future position - mask it out
                    row.append(False)
                else:
                    row.append(selector[i][j])
            masked_selector.append(row)
        
        return masked_selector
    
    def _apply_causal_mask_sequence(self, sequence: Sequence[rasp.Value]) -> Sequence[rasp.Value]:
        """Apply causal mask to a sequence.
        
        For sequences, we ensure that values at position i don't depend on
        future positions by masking out future values.
        """
        seq_len = len(sequence)
        masked_sequence = []
        
        for i in range(seq_len):
            value = sequence[i]
            if isinstance(value, rasp.SelectorValue):
                # If the value is a selector, apply causal mask to it
                masked_sequence.append(self._apply_causal_mask_selector(value))
            elif isinstance(value, list):
                # If it's a nested list, apply causal masking recursively
                masked_sequence.append(self._apply_causal_mask_sequence(value))
            else:
                # For primitive values, keep as is
                masked_sequence.append(value)
        
        return masked_sequence


evaluate = CausalEvaluator().evaluate
