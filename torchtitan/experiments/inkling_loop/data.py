# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reads a document store written by ``prepare_data.py``.

A store is a directory with
    tokens.bin       uint16 token ids, the documents back to back, each one
                     [BOS] ... [EOS]
    doc_offsets.npy  int64, num_documents + 1 offsets into tokens.bin
    manifest.json    how the store was made (ops, mix, counts, tokenizer)
"""

import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from torchtitan.components.data.dataset import TextSequence
from torchtitan.config import Configurable


def read_manifest(path: str) -> dict[str, Any]:
    with open(os.path.join(path, "manifest.json")) as f:
        return json.load(f)


class TokenizedDocumentSource(Configurable):
    """Random access to the documents of a store, as next-token pairs."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        path: str

    def __init__(self, config: Config) -> None:
        self._path = config.path
        self._offsets = np.load(os.path.join(config.path, "doc_offsets.npy"))
        # Opened on first read, so the source pickles without the token array.
        self._tokens: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def __getitem__(self, index: int) -> TextSequence:
        if self._tokens is None:
            self._tokens = np.memmap(
                os.path.join(self._path, "tokens.bin"), dtype=np.uint16, mode="r"
            )
        document = self._tokens[self._offsets[index] : self._offsets[index + 1]]
        document = document.astype(np.int64)
        return TextSequence(input_ids=document[:-1], labels=document[1:])

    def __getstate__(self) -> dict[str, Any]:
        # A pickled np.memmap would copy the whole token array.
        return {**self.__dict__, "_tokens": None}
