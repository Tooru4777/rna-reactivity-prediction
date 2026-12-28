"""Acceptance checks for smoke evidence, without GPU execution or raw data."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "validate_smoke_archive", PROJECT_ROOT / "experiments" / "validate_smoke_archive.py"
)
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)
REFERENCE = PROJECT_ROOT / "results" / "kaggle-v18-df2d87b"
COMMIT = "0123456789abcdef" * 2 + "01234567"
CONTROLS = (
    "transformer_seq4", "transformer_vienna_real7",
    "transformer_vienna_shuffled7", "transformer_vienna_zero7",
)


def write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_rows(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def change_first_row(path, **changes):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    rows[0].update(changes)
    write_rows(path, fields, rows)


@pytest.fixture
def smoke_archive(tmp_path):
    """Small structural fixture; its numbers are not model performance data."""
    root = tmp_path / "results"
    root.mkdir()
    manifest = json.loads((REFERENCE / "run_manifest.json").read_text())
    manifest.update({
        "git_commit": COMMIT, "run_mode": "smoke", "reportable": False,
        "epochs": 1, "validation_seeds": [42], "variants": list(CONTROLS),
    })
    write_json(root / "run_manifest.json", manifest)
    frozen_bytes = (REFERENCE / "similarity_split_manifest.json").read_bytes()
    (root / "similarity_split_manifest.json").write_bytes(frozen_bytes)
    frozen = json.loads(frozen_bytes)
    cv_digest = next(digest for digest, record in frozen["assignments"].items()
                     if record["partition"] == "cv")
    no_overlap = {"train_cv": 0, "train_test": 0, "cv_test": 0}
    write_json(root / "split_report.json", {
        "source": "/kaggle/input/competitions/stanford-ribonanza-rna-folding/train_data.csv",
        "splits_by_seed": {"42": {
            "random": {}, "grouped": {"sequence_overlap": no_overlap},
            "clustered": {"similarity_cluster_overlap": no_overlap},
        }},
    })
    write_json(root / "environment.json", {
        "gpu_names": ["Tesla T4", "Tesla T4"], "data_parallel": True,
    })
    run_keys = [
        {"seed": 42, "split_method": split, "variant_id": variant}
        for split in ("random", "grouped", "clustered") for variant in CONTROLS
    ]
    write_rows(root / "ablation_results.csv", [
        "seed", "split_method", "variant_id", "epoch", "train_loss", "cv_loss",
    ], [{**key, "epoch": 1, "train_loss": 0.3, "cv_loss": 0.2} for key in run_keys])
    write_rows(root / "ablation_summary.csv", [
        "seed", "split_method", "variant_id", "best_cv_loss", "cv_macro_sequence_mae",
        "test_mae", "test_macro_sequence_mae",
    ], [{**key, "best_cv_loss": 0.2, "cv_macro_sequence_mae": 0.2,
         "test_mae": "", "test_macro_sequence_mae": ""} for key in run_keys])
    write_rows(root / "test_results.csv", ["seed", "split_method", "variant_id", "test_mae"], [])
    comparisons = (
        "vienna_real_vs_sequence_only", "vienna_real_vs_position_shuffled",
        "vienna_real_vs_zero_channels",
    )
    bootstrap_rows = [
        {"seed": 42, "split": split, "partition": "cv", "comparison_id": comparison,
         "metric": metric, "point_improvement": 0.01, "ci_lower": -0.01,
         "ci_upper": 0.03, "probability_improvement": 0.7}
        for split in ("random", "grouped", "clustered") for comparison in comparisons
        for metric in ("nucleotide_weighted_mae", "macro_sequence_mae")
    ]
    write_rows(root / "paired_bootstrap_ci.csv", list(bootstrap_rows[0]), bootstrap_rows)
    error_rows = [{**key, "partition": "cv", "sequence_hash": cv_digest} for key in run_keys]
    write_rows(root / "error_analysis_per_sequence.csv", list(error_rows[0]), error_rows)
    health_rows = [{**key, "partition": "cv"} for key in run_keys]
    write_rows(root / "prediction_health.csv", list(health_rows[0]), health_rows)
    return root


@pytest.mark.parametrize("use_download_parent", [False, True])
def test_complete_smoke_receipt_is_score_free_and_records_verification_scope(
    smoke_archive, use_download_parent,
):
    source = smoke_archive.parent if use_download_parent else smoke_archive
    receipt = validator.validate_smoke_archive(source, COMMIT)

    assert receipt["success"] is True
    assert receipt["expected_commit"] == COMMIT
    assert receipt["checks"]["existing_smoke_audit"]["passed"] is True
    assert receipt["checks"]["health"]["prediction_health_initial.csv"] == "not_evaluated_in_smoke"
    assert set(receipt["filehashes"]) >= {"run_manifest.json", "similarity_split_manifest.json"}
    assert "original competition CSV was not read" in receipt["source_verification_scope"]
    assert "sequence_hash" not in json.dumps(receipt)
    assert "0.2" not in json.dumps(receipt)


@pytest.mark.parametrize("field, replacement", [
    ("source_file_sha256", "0" * 64),
    ("source_file_size_bytes", 1),
    ("cohort_sha256", "0" * 64),
    ("cohort_data_sha256", "0" * 64),
    ("similarity_manifest_assignment_sha256", "0" * 64),
])
def test_changed_source_targets_or_cohort_cannot_receive_receipt(smoke_archive, field, replacement):
    path = smoke_archive / "run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest[field] = replacement
    write_json(path, manifest)

    with pytest.raises(ValueError, match=field):
        validator.validate_smoke_archive(smoke_archive, COMMIT)


def test_wrong_training_commit_is_rejected(smoke_archive):
    with pytest.raises(ValueError, match="git_commit mismatch"):
        validator.validate_smoke_archive(smoke_archive, "f" * 40)


@pytest.mark.parametrize("modify_manifest", [False, True])
def test_more_than_one_epoch_is_rejected(smoke_archive, modify_manifest):
    if modify_manifest:
        path = smoke_archive / "run_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["epochs"] = 2
        write_json(path, manifest)
    else:
        change_first_row(smoke_archive / "ablation_results.csv", epoch=2)
    with pytest.raises(ValueError, match="epoch"):
        validator.validate_smoke_archive(smoke_archive, COMMIT)


def test_duplicate_epoch_row_does_not_replace_a_missing_control(smoke_archive):
    path = smoke_archive / "ablation_results.csv"
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    rows[-1] = rows[0].copy()
    write_rows(path, fields, rows)
    with pytest.raises(ValueError, match="12 seed/split/control"):
        validator.validate_smoke_archive(smoke_archive, COMMIT)


@pytest.mark.parametrize("partition", ["test", "train", ""])
def test_non_cv_sequence_errors_are_rejected(smoke_archive, partition):
    change_first_row(smoke_archive / "error_analysis_per_sequence.csv", partition=partition)
    with pytest.raises(ValueError, match="CV rows only"):
        validator.validate_smoke_archive(smoke_archive, COMMIT)


def test_empty_sequence_errors_are_rejected(smoke_archive):
    write_rows(smoke_archive / "error_analysis_per_sequence.csv", ["partition"], [])
    with pytest.raises(ValueError, match="non-empty"):
        validator.validate_smoke_archive(smoke_archive, COMMIT)


def test_existing_audit_still_rejects_finite_test_scores(smoke_archive):
    change_first_row(smoke_archive / "ablation_summary.csv", test_mae=0.2)
    with pytest.raises(RuntimeError, match="locked test partition"):
        validator.validate_smoke_archive(smoke_archive, COMMIT)


def test_existing_audit_still_rejects_test_result_rows(smoke_archive):
    write_rows(smoke_archive / "test_results.csv", ["test_mae"], [{"test_mae": 0.2}])
    with pytest.raises(RuntimeError, match="locked-test result rows"):
        validator.validate_smoke_archive(smoke_archive, COMMIT)


def test_frozen_file_content_must_match_reference_bytes(smoke_archive):
    path = smoke_archive / "similarity_split_manifest.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="frozen-file checksum"):
        validator.validate_smoke_archive(smoke_archive, COMMIT)


@pytest.mark.parametrize("name", ["prediction_health.csv", "prediction_health_initial.csv"])
def test_present_health_artifacts_cannot_contain_test_rows(smoke_archive, name):
    path = smoke_archive / name
    if not path.exists():
        path.write_bytes((smoke_archive / "prediction_health.csv").read_bytes())
    change_first_row(path, partition="test")
    with pytest.raises(ValueError, match="CV-only health"):
        validator.validate_smoke_archive(smoke_archive, COMMIT)


def test_initial_health_when_present_must_cover_complete_grid(smoke_archive):
    path = smoke_archive / "prediction_health_initial.csv"
    source = smoke_archive / "prediction_health.csv"
    path.write_bytes(source.read_bytes())
    receipt = validator.validate_smoke_archive(smoke_archive, COMMIT)
    assert receipt["checks"]["health"][path.name] == "passed"
    change_first_row(path, variant_id="unrequested_variant")
    with pytest.raises(ValueError, match="12-run health grid"):
        validator.validate_smoke_archive(smoke_archive, COMMIT)


def test_initial_health_header_only_is_recorded_as_not_evaluated(smoke_archive):
    path = smoke_archive / "prediction_health_initial.csv"
    write_rows(path, ["seed", "split_method", "partition", "variant_id"], [])
    receipt = validator.validate_smoke_archive(smoke_archive, COMMIT)
    assert receipt["checks"]["health"][path.name] == "not_evaluated_in_smoke"
    assert path.name in receipt["filehashes"]


def test_cli_failure_does_not_create_a_success_receipt(smoke_archive, tmp_path, capsys):
    receipt_path = tmp_path / "receipt.json"
    with pytest.raises(SystemExit) as error:
        validator.main([
            str(smoke_archive), "--expected-commit", "f" * 40,
            "--receipt", str(receipt_path),
        ])
    assert error.value.code == 1
    assert not receipt_path.exists()
    assert not capsys.readouterr().out


def test_cli_writes_json_only_after_all_checks_pass(smoke_archive, tmp_path, capsys):
    receipt_path = tmp_path / "receipt.json"
    validator.main([
        str(smoke_archive.parent), "--expected-commit", COMMIT,
        "--receipt", str(receipt_path),
    ])
    receipt = json.loads(receipt_path.read_text())
    assert receipt["success"] is True
    assert json.loads(capsys.readouterr().out) == receipt
