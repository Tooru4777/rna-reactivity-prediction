"""Compare a local source snapshot with archived development cohorts.

This is a read-only provenance check. It does not train, load checkpoints,
evaluate predictions, reconstruct historical CSVs, or unlock the final test.
An archive checksum match establishes local byte identity, not an official
Kaggle checksum or an independent biological validation.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loading import load_unique_sequence_subset, resolve_ribonanza_train_data


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cohort_data_sha256(frame, columns):
    """Use the archive's declared deterministic CSV serialization contract."""
    class HashWriter:
        def __init__(self):
            self.digest = hashlib.sha256()

        def write(self, value):
            self.digest.update(value.encode("utf-8"))
            return len(value)

        def flush(self):
            pass

    writer = HashWriter()
    frame.loc[:, columns].to_csv(
        writer, index=False, na_rep="<NA>", float_format="%.17g",
        lineterminator="\n", chunksize=4096,
    )
    return writer.digest.hexdigest()


def compare_archive(frame, source, manifest, quality):
    """Classify evidence without assuming a filename proves a data version."""
    sequence_hash = hashlib.sha256(
        "\n".join(sorted(frame["sequence"].unique())).encode("utf-8")
    ).hexdigest()
    target_columns = [c for c in frame if re.fullmatch(r"reactivity_\d+", c)]
    observed = {
        "unique_sequences": int(frame["sequence"].nunique()),
        "profiles": len(frame),
        "finite_targets": int(np.isfinite(frame[target_columns].to_numpy()).sum()),
        "cohort_sha256": sequence_hash,
        "experiment_type_rows": {
            str(k): int(v) for k, v in frame["experiment_type"].value_counts().items()
        },
    }
    expected_source = manifest.get("source_file_sha256")
    expected_data = manifest.get("cohort_data_sha256")
    columns = manifest.get("cohort_data_sha256_columns")
    required_columns = {"sequence", "experiment_type", "SN_filter", *target_columns}
    complete_columns = bool(
        expected_data and columns
        and required_columns.issubset(columns)
        and set(columns).issubset(frame.columns)
        and len(columns) == len(set(columns))
    )
    actual_data = cohort_data_sha256(frame, columns) if complete_columns else None
    observed["cohort_data_sha256"] = actual_data
    checks = {
        "source_sha256": source["sha256"] == expected_source if expected_source else None,
        "source_bytes": (
            source["size_bytes"] == manifest["source_file_size_bytes"]
            if "source_file_size_bytes" in manifest else None
        ),
        "cohort_sha256": sequence_hash == manifest.get("cohort_sha256"),
        "profiles": len(frame) == manifest["filtered_rows"],
        "unique_sequences": observed["unique_sequences"] == manifest["filtered_unique_sequences"],
        "finite_targets": (
            observed["finite_targets"] == quality["valid_reactivity_targets"]
            if "valid_reactivity_targets" in quality else None
        ),
        "experiment_type_rows": (
            observed["experiment_type_rows"] == quality["experiment_type_rows"]
            if "experiment_type_rows" in quality else None
        ),
        "cohort_data_sha256": actual_data == expected_data if actual_data else None,
    }
    cohort_checks = [checks[k] for k in (
        "cohort_sha256", "profiles", "unique_sequences", "finite_targets", "experiment_type_rows"
    )]
    if False in cohort_checks:
        status = "different_cohort"
        action = "rerun_required_for_current_snapshot_claim"
    elif checks["cohort_data_sha256"] is False:
        status = "training_values_mismatch"
        action = "rerun_required_for_current_snapshot_claim"
    elif checks["cohort_data_sha256"] is None:
        status = "insufficient_provenance"
        action = "cannot_certify_training_values_without_historical_evidence"
    elif checks["source_sha256"] is True and checks["source_bytes"] is True:
        status = "source_and_cohort_match"
        action = "no_data_version_rerun_needed"
    else:
        status = "training_values_match_source_unverified_or_different"
        action = "no_training_rerun_for_matching_values_but_review_source_lineage"
    return {
        "status": status,
        "data_version_action": action,
        "checks": checks,
        "observed": observed,
        "expected": {
            "source_sha256": expected_source,
            "cohort_sha256": manifest.get("cohort_sha256"),
            "cohort_data_sha256": expected_data,
            "profiles": manifest["filtered_rows"],
            "unique_sequences": manifest["filtered_unique_sequences"],
        },
        "run_mode": manifest.get("run_mode", "historical_holdout"),
        "archived_reportable_flag": manifest.get("reportable"),
    }


def audit_source(data_path, archive_paths, chunk_size=4096):
    """Read one source and reuse sampled cohorts across compatible archives."""
    path = resolve_ribonanza_train_data(data_path)
    source = {
        "filename": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }
    cohorts = {}
    archives = {}
    for archive_path in archive_paths:
        root = Path(archive_path)
        if root.name in archives:
            raise ValueError(f"Archive names must be unique: {root.name}")
        manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
        quality = json.loads((root / "data_quality_report.json").read_text(encoding="utf-8"))
        key = (manifest["filtered_unique_sequences"], manifest["sample_seed"])
        if key not in cohorts:
            cohorts[key] = load_unique_sequence_subset(
                path, max_sequences=key[0], seed=key[1], chunk_size=chunk_size,
            )
        archives[root.name] = compare_archive(cohorts[key], source, manifest, quality)
    return {
        "audit_schema_version": 1,
        "source": source,
        "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
        "scope": "Source bytes and development cohort values only; no prediction or test evaluation.",
        "limitations": [
            "Matches use archived local fingerprints, not an official Kaggle-published checksum.",
            "The historical OLD CSV was not compared; flag changes and their individual effects are not counted.",
            "Cohort resampling follows the current loader, archived sample size and seed; row order affects selection.",
            "This check does not validate training, model rankings, checkpoint outputs, or final-test eligibility.",
        ],
        "archives": archives,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Explicit current snapshot CSV or its directory")
    parser.add_argument("--archives", nargs="+", required=True, help="Archive directories to compare")
    parser.add_argument("--output", type=Path, help="Write compact JSON; no source rows or local paths are exported")
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--require-match", action="store_true", help="Exit 1 unless every archive's source and cohort match")
    args = parser.parse_args()
    report = audit_source(args.data, args.archives, chunk_size=args.chunk_size)
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized)
    if args.require_match and any(
        item["status"] != "source_and_cohort_match" for item in report["archives"].values()
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
