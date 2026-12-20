"""Load a dataset file from the Hugging Face Hub into memory. Nothing is stored in the project: the file is
fetched into the Hugging Face cache (downloaded once, then read from the cache).

    from laser.datasets.hub import Dataset

    ds = Dataset.from_hub(
        repo_id="owner/dataset",
        filename="data/test.jsonl",
    )

Supported file types: .jsonl, .csv (all values are strings), .parquet (needs pyarrow).
"""
from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, overload

from huggingface_hub import hf_hub_download

Record = dict[str, Any]


# ----------------------------------------------------------------------------
# File readers
# ----------------------------------------------------------------------------
def _read_jsonl(path: Path) -> list[Record]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_csv(path: Path) -> list[Record]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_parquet(path: Path) -> list[Record]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


_READERS: dict[str, Callable[[Path], list[Record]]] = {
    ".jsonl": _read_jsonl,
    ".csv": _read_csv,
    ".parquet": _read_parquet,
}


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
class Dataset:
    """Immutable, ordered collection of dict records."""

    def __init__(self, records: Iterable[Record]):
        self._records: list[Record] = list(records)

    @classmethod
    def from_hub(cls, repo_id: str, filename: str, dataset_name: str | None = None) -> Dataset:
        """Load `filename` from the Hub dataset repo `repo_id`, through the Hugging Face cache.

        `dataset_name` is accepted for backward compatibility and ignored.
        """
        suffix = Path(filename).suffix.lower()
        if suffix not in _READERS:
            raise ValueError(f"Unsupported file type '{suffix}'. Supported: {sorted(_READERS)}")

        local_path = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))
        return cls(_READERS[suffix](local_path))

    # ------------------------------------------------------------------
    # Sequence-like access
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._records)

    @overload
    def __getitem__(self, index: int) -> Record: ...
    @overload
    def __getitem__(self, index: slice) -> Dataset: ...

    def __getitem__(self, index):
        if isinstance(index, slice):
            return type(self)(self._records[index])
        return self._records[index]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n={len(self)}, columns={self.columns})"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @property
    def columns(self) -> list[str]:
        """Field names of the first record (empty for an empty dataset)."""
        return list(self._records[0]) if self._records else []

    def column(self, name: str) -> list[Any]:
        """All values of one field, in order."""
        return [r[name] for r in self._records]

    def select(self, indices: Iterable[int]) -> Dataset:
        """New dataset with the records at `indices`, in that order."""
        return type(self)(self._records[i] for i in indices)

    def filter(self, predicate: Callable[[Record], bool]) -> Dataset:
        """New dataset with only the records for which `predicate` is true."""
        return type(self)(r for r in self._records if predicate(r))

    def batches(self, batch_size: int) -> Iterator[list[Record]]:
        """Yield consecutive lists of up to `batch_size` records."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        for start in range(0, len(self), batch_size):
            yield self._records[start : start + batch_size]
