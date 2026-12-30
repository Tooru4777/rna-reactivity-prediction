"""Validate a downloaded one-epoch V18-cohort smoke archive using only stdlib.

The positional input is either the results directory (containing
run_manifest.json) or a Kaggle download root containing results/run_manifest.json.
No recursive directory search is performed. Source fingerprints are compared
with the repository V18 reference as reported by the training runtime; this
validator does not open or independently hash the original competition CSV.
"""

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = PROJECT_ROOT / "results" / "kaggle-v18-df2d87b"
CONTROLS = (
    "transformer_seq4", "transformer_vienna_real7",
    "transformer_vienna_shuffled7", "transformer_vienna_zero7",
)
SPLITS = ("random", "grouped", "clustered")
SOURCE_FIELDS = (
    "source_file_sha256", "source_file_size_bytes", "cohort_sha256",
    "cohort_data_sha256", "similarity_manifest_sha256",
    "similarity_manifest_assignment_sha256",
)
REQUIRED_FILES = (
    "run_manifest.json", "split_report.json", "environment.json",
    "ablation_summary.csv", "test_results.csv", "paired_bootstrap_ci.csv",
    "ablation_results.csv", "error_analysis_per_sequence.csv",
    "similarity_split_manifest.json", "prediction_health.csv",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def resolve_archive_directory(directory):
    """Accept only an explicit results directory or its direct download parent."""
    requested = Path(directory).expanduser()
    candidates = [
        candidate for candidate in (requested, requested / "results")
        if (candidate / "run_manifest.json").is_file()
    ]
    require(
        len(candidates) == 1,
        "Input must unambiguously contain run_manifest.json directly or under results/",
    )
    return candidates[0].resolve()


def run_existing_smoke_audit(directory):
    """Load the runner's definitions without executing its main entrypoint."""
    path = PROJECT_ROOT / "kaggle" / "gpu_ablation.py"
    spec = importlib.util.spec_from_file_location("smoke_archive_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Keep stdout available for the machine-readable receipt.
    with contextlib.redirect_stdout(sys.stderr):
        module.audit_smoke_results(directory, 1000, CONTROLS)


def validate_smoke_archive(directory, expected_commit, reference=DEFAULT_REFERENCE):
    """Return a score-free receipt only after every smoke contract passes."""
    require(
        isinstance(expected_commit, str)
        and re.fullmatch(r"[0-9a-f]{40}", expected_commit),
        "Expected commit must be an exact lowercase 40-character SHA",
    )
    root = resolve_archive_directory(directory)
    reference = Path(reference).expanduser().resolve()
    reference_manifest = read_json(reference / "run_manifest.json")
    manifest = read_json(root / "run_manifest.json")
    require(
        reference_manifest.get("filtered_unique_sequences") == 1000,
        "Reference must describe the existing 1000-sequence development cohort",
    )
    require(manifest.get("git_commit") == expected_commit, "Pinned git_commit mismatch")
    require(manifest.get("validation_seeds") == [42], "Smoke must use validation seed 42 only")
    require(type(manifest.get("epochs")) is int and manifest["epochs"] == 1,
            "Smoke must have an epoch limit of exactly 1")
    require(manifest.get("sample_seed") == 42, "Smoke must use cohort sample seed 42")
    require(manifest.get("split_method") == "all", "Smoke must run all three development splits")
    require(
        manifest.get("filtered_rows") == reference_manifest.get("filtered_rows"),
        "V18 filtered profile count mismatch",
    )
    for field in SOURCE_FIELDS:
        require(field in reference_manifest, f"Reference is missing {field}")
        require(manifest.get(field) == reference_manifest[field], f"V18 {field} mismatch")

    frozen_path = root / "similarity_split_manifest.json"
    frozen_reference_path = reference / "similarity_split_manifest.json"
    frozen_hash = file_sha256(frozen_path)
    require(
        file_sha256(frozen_reference_path) == reference_manifest["similarity_manifest_sha256"],
        "Repository V18 frozen-file checksum mismatch",
    )
    require(frozen_hash == reference_manifest["similarity_manifest_sha256"],
            "Downloaded frozen-file checksum mismatch")
    frozen = read_json(frozen_path)
    assignments = frozen["assignments"]
    canonical_assignments = "\n".join(
        f"{digest}\t{record['cluster_id']}\t{record['partition']}"
        for digest, record in sorted(assignments.items())
    )
    assignment_hash = hashlib.sha256(canonical_assignments.encode("utf-8")).hexdigest()
    require(
        assignment_hash == frozen.get("assignment_sha256")
        == reference_manifest["similarity_manifest_assignment_sha256"],
        "Frozen assignment checksum mismatch",
    )
    require(len(assignments) == 1000, "Frozen cohort must contain exactly 1000 assignments")
    require(frozen.get("source_sha256") == manifest["source_file_sha256"],
            "Frozen manifest source checksum mismatch")

    run_existing_smoke_audit(root)

    expected_grid = {("42", split, variant) for split in SPLITS for variant in CONTROLS}
    epochs = read_csv(root / "ablation_results.csv")
    epoch_keys = [(row.get("seed"), row.get("split_method"), row.get("variant_id"))
                  for row in epochs]
    require(len(epoch_keys) == 12 and set(epoch_keys) == expected_grid,
            "Epoch results must contain exactly the 12 seed/split/control runs")
    require(all(row.get("epoch") == "1" for row in epochs),
            "Every smoke epoch result must be epoch 1")

    errors = read_csv(root / "error_analysis_per_sequence.csv")
    require(bool(errors), "Sequence-error artifact must be non-empty")
    require(all(row.get("partition") == "cv" for row in errors),
            "Sequence-error artifact must contain CV rows only")
    error_keys = {(row.get("seed"), row.get("split_method"), row.get("variant_id"))
                  for row in errors}
    require(error_keys == expected_grid, "Sequence-error artifact must cover the 12 smoke runs")
    require(all(row.get("sequence_hash") in assignments for row in errors),
            "Sequence-error artifact contains a sequence outside the V18 cohort")

    health_checks = {}
    for name in ("prediction_health.csv", "prediction_health_initial.csv"):
        path = root / name
        # The queued smoke runtime emits initial health only in development
        # mode. Do not invent that evidence or require a replacement GPU run.
        if name == "prediction_health_initial.csv" and not path.exists():
            health_checks[name] = "not_evaluated_in_smoke"
            continue
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = set(reader.fieldnames or [])
            rows = list(reader)
        if name == "prediction_health_initial.csv" and not rows:
            require({"seed", "split_method", "partition", "variant_id"} <= columns,
                    "Initial health artifact is empty without a valid health header")
            health_checks[name] = "not_evaluated_in_smoke"
            continue
        require(bool(rows) and all(row.get("partition") == "cv" for row in rows),
                f"{name} must contain non-empty CV-only health rows")
        keys = [(row.get("seed"), row.get("split_method"), row.get("variant_id"))
                for row in rows]
        require(len(keys) == 12 and set(keys) == expected_grid,
                f"{name} must contain the complete unique 12-run health grid")
        health_checks[name] = "passed"

    hashes = {name: file_sha256(root / name) for name in REQUIRED_FILES}
    if (root / "prediction_health_initial.csv").is_file():
        hashes["prediction_health_initial.csv"] = file_sha256(root / "prediction_health_initial.csv")
    hashes["reference/run_manifest.json"] = file_sha256(reference / "run_manifest.json")
    hashes["reference/similarity_split_manifest.json"] = file_sha256(frozen_reference_path)
    return {
        "success": True,
        "expected_commit": expected_commit,
        "reference": reference.name,
        "checks": {
            "existing_smoke_audit": {
                "passed": True,
                "covers": [
                    "non_reportable_mode", "T4_x2", "split_overlap",
                    "summary_grid_and_empty_test_scores", "empty_test_results",
                    "finite_CV_bootstrap_controls",
                ],
            },
            "additional": {
                "reported_source_and_cohort_match_v18": True,
                "frozen_assignments_match_v18": True,
                "pinned_commit": True,
                "one_epoch_12_run_grid": True,
                "cv_only_sequence_errors": True,
            },
            "health": health_checks,
        },
        "source_verification_scope": (
            "Compared artifact-reported runtime fingerprints with V18; "
            "the original competition CSV was not read by this validator."
        ),
        "filehashes": hashes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="Results directory or direct Kaggle download parent")
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                        help="Reference archive directory (default: repository V18)")
    parser.add_argument("--receipt", type=Path,
                        help="New JSON receipt path; created only after all checks pass")
    args = parser.parse_args(argv)
    try:
        receipt = validate_smoke_archive(args.directory, args.expected_commit, args.reference)
        payload = json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n"
        if args.receipt is not None:
            with args.receipt.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Smoke archive validation failed: {error}\n")
    print(payload, end="")


if __name__ == "__main__":
    main()
