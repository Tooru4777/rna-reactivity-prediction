"""Metadata-only precursor, not an eligible final-test manifest or access gate.

Implements protocol v1 metadata eligibility and profile identity only. Complete
history, similarity exclusion, selection, clustering and lock remain separate.
The caller must supply the expected snapshot fingerprint before any CSV parsing.
No target values, folding, prediction or sampling are performed here.
"""

import csv
from dataclasses import dataclass
import hashlib
import re

import pandas as pd


COLUMNS = ("sequence", "sequence_id", "experiment_type", "SN_filter")
ASSAYS = {"2A3_MaP", "DMS_MaP"}


@dataclass(frozen=True)
class MetadataProfile:
    row_ordinal: int
    sequence: str
    sequence_id: str
    experiment_type: str


def _fingerprint(handle):
    handle.seek(0)
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(block)
        size += len(block)
    handle.seek(0)
    return {"sha256": digest.hexdigest(), "size_bytes": size}


def scan_metadata(source, *, expected_sha256, expected_size_bytes, chunk_size=8192):
    """Return eligible profiles and a score-free receipt after full validation.

CSV data-row ordinals are zero based, excluding the header. Duplicate sequence,
assay and sequence_id values are retained as distinct experimental profiles.
This collects metadata in memory; it is a tested precursor, not a full-corpus
performance certification. Returned sequences must remain private.
"""
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("A lowercase SHA-256 snapshot fingerprint is required")
    if type(expected_size_bytes) is not int or expected_size_bytes <= 0:
        raise ValueError("Expected source size must be a positive integer")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    expected = {"sha256": expected_sha256, "size_bytes": expected_size_bytes}
    profiles = []
    rows = 0
    with open(source, "rb") as handle:
        if _fingerprint(handle) != expected:
            raise ValueError("Source fingerprint mismatch before metadata parsing")
        # Inspect header names only, including duplicate required fields. Never
        # read a target cell through this text reader.
        header = next(csv.reader([handle.readline().decode("utf-8-sig")]))
        if any(header.count(name) != 1 for name in COLUMNS):
            raise ValueError("Missing or duplicate required metadata columns")
        handle.seek(0)
        for chunk in pd.read_csv(
            handle, usecols=list(COLUMNS), dtype=str, keep_default_na=False,
            skip_blank_lines=False, chunksize=chunk_size, encoding="utf-8-sig",
        ):
            for offset, values in enumerate(chunk.loc[:, list(COLUMNS)].itertuples(index=False, name=None)):
                sequence, sequence_id, assay, quality = values
                if quality not in {"0", "0.0", "1", "1.0"}:
                    raise ValueError(f"Invalid SN_filter at data row {rows + offset}")
                if quality not in {"1", "1.0"}:
                    continue
                if not re.fullmatch(r"[ACGU]{1,206}", sequence) or assay not in ASSAYS:
                    continue
                if not sequence_id.strip():
                    raise ValueError(f"Missing sequence_id at data row {rows + offset}")
                profiles.append(MetadataProfile(rows + offset, sequence, sequence_id, assay))
            rows += len(chunk)
        if _fingerprint(handle) != expected:
            raise ValueError("Source changed during metadata parsing")
    receipt = {
        "schema_version": 1,
        "scope": "metadata eligibility precursor only; no final cohort selected",
        "source": expected,
        "source_rows": rows,
        "eligible_profiles": len(profiles),
        "eligible_unique_sequences": len({p.sequence for p in profiles}),
        "parsed_columns": list(COLUMNS),
        "row_ordinal": "zero-based CSV data record, excluding header; blank records are not skipped",
        "reactivity_columns_parsed": False,
        "final_test_access_allowed": False,
        "eligible_final_manifest_created": False,
    }
    return profiles, receipt
