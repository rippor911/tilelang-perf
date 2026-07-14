#!/usr/bin/env python3
"""JSONL/CSV helpers for non-invasive MoE profiling tools."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def ensure_parent(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def read_jsonl(path: str | Path) -> list[dict]:
    records: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: JSONL record must be an object")
            records.append(value)
    return records


def write_jsonl(path: str | Path, records: Iterable[Mapping], append: bool = False) -> Path:
    target = ensure_parent(path)
    mode = "a" if append else "w"
    with target.open(mode, encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), sort_keys=True, separators=(",", ":")))
            handle.write("\n")
    return target


def _fieldnames_from_records(records: Sequence[Mapping]) -> list[str]:
    fields: list[str] = []
    seen: set[str] = set()
    for record in records:
        for key in record.keys():
            if key not in seen:
                fields.append(str(key))
                seen.add(str(key))
    return fields


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def write_csv(path: str | Path, records: Iterable[Mapping], fieldnames: Sequence[str] | None = None) -> Path:
    target = ensure_parent(path)
    materialized = [dict(record) for record in records]
    if fieldnames is None:
        fieldnames = _fieldnames_from_records(materialized)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for record in materialized:
            writer.writerow(record)
    return target


def records_from_file(path: str | Path) -> list[dict]:
    suffix = Path(path).suffix.lower()
    if suffix == ".jsonl":
        return read_jsonl(path)
    if suffix == ".csv":
        return read_csv(path)
    raise ValueError(f"unsupported result file extension: {path}")


def flatten_record(record: Mapping, prefix: str = "") -> dict:
    """Flatten nested dicts for CSV output while preserving scalar fields."""
    flat: dict = {}
    for key, value in record.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(flatten_record(value, name))
        elif isinstance(value, (str, int, float, bool)) or value is None:
            flat[name] = value
        else:
            flat[name] = json.dumps(value, sort_keys=True)
    return flat


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read, validate, and convert MoE profiling result files.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="Validate JSONL or CSV result files.")
    validate.add_argument("paths", nargs="+")

    convert = subparsers.add_parser("convert", help="Convert JSONL to CSV or CSV to JSONL.")
    convert.add_argument("input")
    convert.add_argument("output")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            total = 0
            for path in args.paths:
                count = len(records_from_file(path))
                total += count
                print(f"PASS {path}: {count} records")
            print(f"PASS total_records={total}")
            return 0

        if args.command == "convert":
            records = records_from_file(args.input)
            output_suffix = Path(args.output).suffix.lower()
            if output_suffix == ".jsonl":
                write_jsonl(args.output, records)
            elif output_suffix == ".csv":
                write_csv(args.output, [flatten_record(record) for record in records])
            else:
                raise ValueError(f"unsupported output extension: {args.output}")
            print(f"PASS wrote {len(records)} records to {args.output}")
            return 0

        parser.error(f"unknown command: {args.command}")
        return 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
