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
"""Basic encoder for inputs with a fixed vocabulary."""

import abc
from typing import Any, List, Optional, Sequence

from tracr.craft import bases


class Encoder(abc.ABC):
  """Encodes a list of tokens into a list of inputs for a transformer model.

  The abstract class does not make assumptions on the input and output types,
  and we have different encoders for different input types.
  """

  @abc.abstractmethod
  def encode(self, inputs: List[Any]) -> List[Any]:
    return list()

  @abc.abstractmethod
  def decode(self, encodings: List[Any]) -> List[Any]:
    return list()

  @property
  def pad_token(self) -> Optional[str]:
    return None

  @property
  def bos_token(self) -> Optional[str]:
    return None

  @property
  def pad_encoding(self) -> Optional[int]:
    return None

  @property
  def bos_encoding(self) -> Optional[int]:
    return None


class NumericalEncoder(Encoder):
  """Encodes numerical variables (simply using the identity mapping)."""

  def encode(self, inputs: List[float]) -> List[float]:
    return inputs

  def decode(self, encodings: List[float]) -> List[float]:
    return encodings


class CategoricalEncoder(Encoder):
    """Encodes categorical variables with a fixed vocabulary."""

    def __init__(self, basis: Sequence[bases.BasisDirection], enforce_bos:
        bool=False, bos_token: Optional[str]=None, pad_token: Optional[str]
        =None, max_seq_len: Optional[int]=None):
        """Initialises. If enforce_bos is set, ensures inputs start with it."""
        self._basis = list(basis)
        self._enforce_bos = enforce_bos
        self._bos_token = bos_token
        self._pad_token = pad_token
        self._max_seq_len = max_seq_len

        # Build vocabulary: basis values first, then bos_token and pad_token
        self._value_to_index = {}
        for i, direction in enumerate(self._basis):
            self._value_to_index[direction] = i

        # Add special tokens to vocabulary
        self._bos_encoding = None
        self._pad_encoding = None

        if bos_token is not None:
            self._bos_encoding = len(self._value_to_index)
            self._value_to_index[bos_token] = self._bos_encoding

        if pad_token is not None:
            self._pad_encoding = len(self._value_to_index)
            self._value_to_index[pad_token] = self._pad_encoding

    def encode(self, inputs: List[bases.Value]) -> List[int]:
        """Encodes a list of tokens into integer encodings."""
        # Handle enforce_bos: prepend bos_token if needed
        if self._enforce_bos and self._bos_token is not None:
            if not inputs or inputs[0] != self._bos_token:
                inputs = [self._bos_token] + list(inputs)

        # Truncate if max_seq_len is set
        if self._max_seq_len is not None:
            inputs = inputs[:self._max_seq_len]

        # Map each value to its index
        return [self._value_to_index[val] for val in inputs]

    def decode(self, encodings: List[int]) -> List[bases.Value]:
        """Recover the tokens that corresponds to `ids`. Inverse of __call__."""
        # Build reverse mapping
        index_to_value = {v: k for k, v in self._value_to_index.items()}

        # Map each index back to its value
        result = []
        for idx in encodings:
            if idx in index_to_value:
                result.append(index_to_value[idx])
            else:
                # Handle unknown indices - could raise error or return None
                result.append(None)
        return result

    @property
    def vocab_size(self) -> int:
        """Returns the size of the vocabulary."""
        return len(self._value_to_index)

    @property
    def bos_token(self) -> Optional[str]:
        """Returns the beginning-of-sequence token."""
        return self._bos_token

    @property
    def pad_token(self) -> Optional[str]:
        """Returns the padding token."""
        return self._pad_token

    @property
    def bos_encoding(self) -> Optional[int]:
        """Returns the encoding for the beginning-of-sequence token."""
        return self._bos_encoding

    @property
    def pad_encoding(self) -> Optional[int]:
        """Returns the encoding for the padding token."""
        return self._pad_encoding
