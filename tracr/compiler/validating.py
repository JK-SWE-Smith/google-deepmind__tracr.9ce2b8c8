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

import dataclasses
import queue
from typing import Sequence, Union

from tracr.rasp import rasp


@dataclasses.dataclass
class TracrUnsupportedExpr:
  """An uncompilable expression and the reason it's not compilable."""

  expr: rasp.RASPExpr
  reason: str


def _static_validate_expr(expr: rasp.RASPExpr) -> TracrUnsupportedExpr | None:
  """Returns TracrUnsupportedExpr if `expr` is not supported by Tracr."""
  if isinstance(expr, rasp.TokensType) and rasp.is_numerical(expr):
    return TracrUnsupportedExpr(
        expr=expr, reason="tokens should always be categorical."
    )
  if isinstance(expr, rasp.IndicesType) and rasp.is_numerical(expr):
    return TracrUnsupportedExpr(
        expr=expr, reason="tokens should always be categorical."
    )

  if isinstance(expr, rasp.Select):
    if not rasp.is_categorical(expr.keys):
      return TracrUnsupportedExpr(
          expr=expr,
          reason="Select keys must be categorical.",
      )
    if not rasp.is_categorical(expr.queries):
      return TracrUnsupportedExpr(
          expr=expr,
          reason="Select queries must be categorical.",
      )

  if isinstance(expr, rasp.Aggregate):
    if rasp.get_encoding(expr) != rasp.get_encoding(expr.sop):
      return TracrUnsupportedExpr(
          expr=expr,
          reason=(
              "An aggregate's output encoding must match its input encoding."
              f" Input: {rasp.get_encoding(expr)}  "
              f" Output: {rasp.get_encoding(expr.sop)}  "
          ),
      )

    if rasp.is_categorical(expr) and expr.default is not None:
      return TracrUnsupportedExpr(
          expr=expr,
          reason="Categorical aggregate only supports None as default value.",
      )
    if rasp.is_numerical(expr) and expr.default != 0:
      return TracrUnsupportedExpr(
          expr=expr,
          reason="Numerical aggregate only supports 0 as default value.",
      )

  if isinstance(expr, rasp.SequenceMap):
    if not isinstance(expr, rasp.LinearSequenceMap) and not all(
        rasp.is_categorical(x) for x in (expr.fst, expr.snd, expr)
    ):
      return TracrUnsupportedExpr(
          expr=expr,
          reason=(
              "(Non-linear) SequenceMap only supports categorical"
              " inputs/outputs."
          ),
      )

    if isinstance(expr, rasp.LinearSequenceMap) and not all(
        rasp.is_numerical(x) for x in (expr.fst, expr.snd, expr)
    ):
      return TracrUnsupportedExpr(
          expr=expr,
          reason="LinearSequenceMap only supports numerical inputs/outputs.",
      )


class DynamicValidationEvaluator(rasp.DefaultRASPEvaluator):
    """Evaluates RASP program but raises exceptions to anticipate compiler issues.

  Most features not supported by Tracr are specific input/output types for
  some SOp types and can be checked statically. For example, Tracr does not
  support Aggregate operations with different input and output encodings
  (instead, explicit conversion via a Map is required).

  There are some specific aggregate operations that are not supported and have
  to be checked dynamically. For example, Tracr does not support categorical
  Aggregate operations that require non-trival aggregation (eg, averaging
  tokens instead of moving tokens).
  """

    def __init__(self):
        """Initializes the DynamicValidationEvaluator."""
        super().__init__()
        self.unsupported_exprs = []

    def evaluate(self, expr: rasp.RASPExpr, xs: Sequence[rasp.Value]) -> Union[
        Sequence[rasp.Value], rasp.SelectorValue]:
        """Evaluates the RASP expression and checks for dynamic validation issues.
    
        Args:
            expr: RASP expression to evaluate
            xs: Input sequence of values
            
        Returns:
            The result of evaluating the expression
        """
        # First, perform the normal evaluation
        result = super().evaluate(expr, xs)
        
        # Then, check for dynamic issues by traversing the expression graph
        self._check_dynamic_constraints(expr, xs)
        
        return result
    
    def _check_dynamic_constraints(
        self, expr: rasp.RASPExpr, xs: Sequence[rasp.Value]
    ):
        """Checks for dynamic validation constraints in the expression graph.
        
        Args:
            expr: RASP expression to check
            xs: Input sequence of values
        """
        expr_queue = queue.Queue()
        visited_exprs = set()
        
        def visit_raspexpr(e: rasp.RASPExpr):
            if e.name in visited_exprs:
                return
            visited_exprs.add(e.name)
            
            # Check for categorical aggregate with non-trivial aggregation
            if isinstance(e, rasp.Aggregate):
                if rasp.is_categorical(e):
                    # For categorical aggregates, check if the aggregation is trivial
                    # (i.e., just moving tokens) vs non-trivial (e.g., averaging)
                    # This can only be determined dynamically by examining the result
                    if xs is not None:
                        # Get the result of the aggregate
                        result = super().evaluate(e, xs)
                        if isinstance(result, rasp.SelectorValue):
                            # Check if this is a trivial aggregation
                            # Trivial aggregation: each output position corresponds
                            # to exactly one input position (like a selector)
                            # Non-trivial: multiple inputs contribute to one output
                            # (like counting or averaging)
                            pass  # Further dynamic checks would go here
            
            # Check for other dynamic issues
            if isinstance(e, rasp.Aggregate):
                if rasp.is_categorical(e):
                    # Categorical aggregate with selector that has multiple matches
                    # would require non-trivial aggregation
                    if e.selector is not None and xs is not None:
                        # Evaluate the selector to check if it matches multiple tokens
                        selector_result = super().evaluate(e.selector, xs)
                        if isinstance(selector_result, rasp.SelectorValue):
                            # Check if any position has multiple True values
                            # (indicating non-trivial aggregation)
                            for i in range(len(xs)):
                                matches = sum(selector_result.value[i])
                                if matches > 1:
                                    self.unsupported_exprs.append(
                                        TracrUnsupportedExpr(
                                            expr=e,
                                            reason=(
                                                "Categorical aggregate with selector "
                                                "that matches multiple tokens requires "
                                                "non-trivial aggregation (e.g., counting "
                                                "or averaging), which Tracr does not support."
                                            ),
                                        )
                                    )
                                    break
            
            # Continue BFS traversal
            for child in e.children:
                if child.name not in visited_exprs:
                    expr_queue.put(child)
        
        expr_queue.put(expr)
        while not expr_queue.empty():
            visit_raspexpr(expr_queue.get())


def static_validate(program: rasp.RASPExpr) -> list[TracrUnsupportedExpr]:
  """Performs static checks to see if `program` can be compiled.

  Args:
    program: RASP program to validate

  Returns:
    list of all unsupported subexpressions detectable statically.
  """
  expr_queue = queue.Queue()
  unsupported_exprs = []
  visited_exprs = set()

  # Breadth-first search over the RASP expression graph.
  def visit_raspexpr(expr: rasp.RASPExpr):
    visited_exprs.add(expr.name)
    unsupported_expr = _static_validate_expr(expr)
    if unsupported_expr:
      unsupported_exprs.append(unsupported_expr)

    for child_expr in expr.children:
      if child_expr.name not in visited_exprs:
        expr_queue.put(child_expr)

  expr_queue.put(program)
  while not expr_queue.empty():
    visit_raspexpr(expr_queue.get())

  return unsupported_exprs


def dynamic_validate(
    program: rasp.RASPExpr, xs: Sequence[rasp.Value] | None = None
) -> list[TracrUnsupportedExpr]:
  """Checks if `program` can be compiled for input `xs`.

  Args:
    program: RASP program to validate
    xs: Input sequence to use for dynamic compiler check. If None, only do
      static checks.

  Returns:
    list of all unsupported expressions according to the dynamic validation
  """
  validation_evaluator = DynamicValidationEvaluator()
  validation_evaluator.evaluate(expr=program, xs=xs)
  return validation_evaluator.unsupported_exprs


def validate(
    program: rasp.RASPExpr, xs: Sequence[rasp.Value] | None = None
) -> list[TracrUnsupportedExpr]:
  """Checks if `program` can be compiled for input `xs`.

  Args:
    program: RASP program to validate
    xs: Input sequence to use for dynamic compiler check. If None, only do
      static checks.

  Returns:
    list of all unsupported expressions
  """
  static_unsupported = static_validate(program)
  if xs is not None:
    dynamic_unsupported = dynamic_validate(program, xs)
    return static_unsupported + dynamic_unsupported
  return static_unsupported
