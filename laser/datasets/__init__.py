"""Datasets always come from the Hugging Face Hub (read through the Hugging Face cache, nothing is stored in the project). A formatter turns each raw
row into a standard record (see spec.py); an optional `clean` hook then filters or fixes the whole list."""
from __future__ import annotations

from ..registry import FORMATTERS, register_formatter
from ..spec import DatasetSpec


@register_formatter("identity")
def identity(row):
    return row


def fetch_rows(spec: DatasetSpec) -> list[dict]:
    from .hub import Dataset
    rows = []
    for f in ([spec.files] if isinstance(spec.files, str) else spec.files):
        part = Dataset.from_hub(spec.repo_id, f, spec.name)
        rows.extend(part[i] for i in range(len(part)))
    return rows


def build_eval_records(dataset) -> list[dict]:
    """One DatasetSpec, or a list of them (records of a list are tagged meta['benchmark'] with the spec's name)."""
    if not isinstance(dataset, (list, tuple)):
        return build_records(dataset)
    out = []
    for spec in dataset:
        for r in build_records(spec):
            out.append({**r, "meta": {**(r.get("meta") or {}), "benchmark": spec.name}})
    return out


def build_records(spec: DatasetSpec) -> list[dict]:
    fmt = FORMATTERS.get(spec.format)
    records = [r for r in (fmt(row) for row in fetch_rows(spec)) if r is not None]
    if spec.clean:
        records = spec.clean(records)
    return records[: spec.limit] if spec.limit else records
