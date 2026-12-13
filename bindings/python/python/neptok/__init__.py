"""Typed Python interface to the Rust Neptok library."""
from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, NamedTuple

from ._native import Native

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

__version__ = "0.1.0"
Path = str | os.PathLike[str]


class Token(NamedTuple):
    kind: str
    value: str | int


def _count(value: int) -> int:
    if type(value) is not int:
        raise TypeError("expected an integer")
    if value < 0:
        raise ValueError("expected a nonnegative integer")
    return value


def _ids(ids: list[int]) -> list[int]:
    if not isinstance(ids, list) or any(type(i) is not int for i in ids):
        raise TypeError("expected list[int]")
    return ids


def _buffer(array, dtype: str) -> bytes:
    import numpy as np
    if not isinstance(array, np.ndarray) or array.dtype != np.dtype(dtype):
        raise TypeError(f"expected NumPy dtype {dtype}")
    if array.ndim != 1 or not array.flags.c_contiguous:
        raise ValueError("expected a contiguous one-dimensional array")
    return array.tobytes()


class Tokenizer:
    """Load or train once. Concurrent calls share the immutable Rust model."""

    def __init__(self, native: Native):
        self._native = native
        (self.vocab_size, self.native_vocab_size, self.base_vocab_size,
         self.model_version, self.bos_token_id, self.eos_token_id,
         self.pad_token_id) = native.info()

    @classmethod
    def from_file(cls, path: Path, *, cache_capacity: int = 0) -> Tokenizer:
        return cls(Native.load(os.fspath(path), _count(cache_capacity)))

    @classmethod
    def train(cls, path: Path, merges: int | None = None, min_frequency: int = 2,
              workers: int = 1, backend: str = "optimized", *,
              cache_capacity: int = 0, vocab_size: int | None = None,
              min_grapheme_frequency: int = 1, max_base_graphemes: int | None = None,
              jsonl: bool = False, max_record_bytes: int | None = None,
              max_input_bytes: int | None = None) -> Tokenizer:
        if merges is not None and vocab_size is not None:
            raise ValueError("choose merges or vocab_size")
        for n in (vocab_size, min_grapheme_frequency, max_base_graphemes, max_record_bytes, max_input_bytes):
            if n is not None:
                _count(n)
        budget = 500 if merges is None else _count(merges)
        policy = (vocab_size, min_grapheme_frequency, max_base_graphemes, jsonl,
                  max_record_bytes, max_input_bytes)
        result = cls(Native.train(os.fspath(path), (budget, _count(min_frequency)),
                                  _count(workers), backend, _count(cache_capacity), policy))
        result._requested = vocab_size if vocab_size is not None else result.base_vocab_size + budget + 259
        return result

    @property
    def training_stats(self) -> dict[str, float | int] | None:
        stats = self._native.training_stats()
        if not stats:
            return None
        return dict(json.loads(stats), requested_vocab_size=self._requested, actual_vocab_size=self.vocab_size,
                    early_stop=self.vocab_size < self._requested)

    @property
    def cache_stats(self) -> dict[str, int]:
        return dict(zip(("hits", "misses", "entries"), self._native.cache_stats()))

    def save(self, path: Path) -> None:
        self._native.save(os.fspath(path))

    def token_to_id(self, token: str) -> int | None:
        return self._native.token_to_id(token)

    def id_to_token(self, token_id: int) -> Token:
        kind, value = self._native.id_to_token(_count(token_id))
        return Token(kind, int(value) if kind == "byte" else value)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        return self._native.encode(text, add_bos, add_eos)

    def decode(self, ids: list[int] | NDArray[np.uint32],
               skip_special_tokens: bool = False) -> str:
        if isinstance(ids, list):
            return self._native.decode(_ids(ids), skip_special_tokens)
        if not hasattr(ids, "dtype"):
            raise TypeError("expected list[int] or NumPy array")
        import numpy as np
        return self.decode_batch_numpy(ids, np.array([0, ids.size], dtype="<u8"),
                                       skip_special_tokens=skip_special_tokens)[0]

    def encode_batch(self, texts: list[str], workers: int = 1, add_bos: bool = False,
                     add_eos: bool = False) -> list[list[int]]:
        if not isinstance(texts, list):
            raise TypeError("expected a list of strings")
        return self._native.encode_batch(texts, _count(workers), add_bos, add_eos)

    def decode_batch(self, ids: list[list[int]], workers: int = 1,
                     skip_special_tokens: bool = False) -> list[str]:
        if not isinstance(ids, list):
            raise TypeError("expected a list of lists")
        for i, row in enumerate(ids):
            try:
                _ids(row)
            except TypeError as exc:
                raise TypeError(f"batch item {i}: {exc}") from exc
        return self._native.decode_batch(ids, _count(workers), skip_special_tokens)

    def encode_numpy(self, text: str, add_bos: bool = False,
                     add_eos: bool = False) -> NDArray[np.uint32]:
        return self.encode_batch_numpy([text], 1, add_bos, add_eos)[0]

    def encode_batch_numpy(self, texts: list[str], workers: int = 1,
                           add_bos: bool = False, add_eos: bool = False
                           ) -> tuple[NDArray[np.uint32], NDArray[np.uint64]]:
        import numpy as np
        if not isinstance(texts, list):
            raise TypeError("expected a list of strings")
        values, offsets = self._native.packed(texts, _count(workers), add_bos, add_eos)
        return np.frombuffer(values, "<u4"), np.frombuffer(offsets, "<u8")

    def decode_batch_numpy(self, values: NDArray[np.uint32], offsets: NDArray[np.uint64],
                           workers: int = 1, skip_special_tokens: bool = False) -> list[str]:
        return self._native.unpack(_buffer(values, "<u4"), _buffer(offsets, "<u8"),
                                   _count(workers), skip_special_tokens)

    def tokenize_file(self, input_path: Path, output_dir: Path, workers: int = 1,
                      batch_size: int = 4096, batch_bytes: int = 16 << 20,
                      record_bytes: int = 4 << 20, add_bos: bool = False,
                      add_eos: bool = False, json_field: str | None = None) -> dict:
        limits = tuple(map(_count, (workers, batch_size, batch_bytes, record_bytes)))
        return json.loads(self._native.tokenize_file(os.fspath(input_path),
                          os.fspath(output_dir), limits, (add_bos, add_eos), json_field))

    def validate_dataset(self, output_dir: Path) -> dict:
        return json.loads(self._native.validate(os.fspath(output_dir)))

    def open_dataset(self, output_dir: Path) -> tuple[NDArray[np.uint32], NDArray[np.uint64]]:
        """Validate before opening read-only memory maps. Empty values use an empty array."""
        import numpy as np
        stats = self.validate_dataset(output_dir)
        values = (np.memmap(os.path.join(output_dir, "tokens.bin"), "<u4", "r")
                  if stats["tokens"] else np.empty(0, dtype="<u4"))
        offsets = np.memmap(os.path.join(output_dir, "offsets.bin"), "<u8", "r")
        return values, offsets
