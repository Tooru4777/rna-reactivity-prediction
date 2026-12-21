"""Source-audit decisions must distinguish new cohorts from unused-field edits."""

import hashlib
import json

import pandas as pd
import pytest

from experiments.audit_data_source import audit_source, cohort_data_sha256, compare_archive


COLUMNS = ["sequence", "experiment_type", "SN_filter", "reactivity_0001"]
CANONICAL_CSV = (
    "sequence,experiment_type,SN_filter,reactivity_0001\n"
    "ACGU,DMS_MaP,1,0.25\n"
    "UGCA,2A3_MaP,1,0.5\n"
)


@pytest.fixture
def evidence():
    frame = pd.DataFrame({
        "sequence": ["ACGU", "UGCA"],
        "experiment_type": ["DMS_MaP", "2A3_MaP"],
        "SN_filter": [1.0, 1.0],
        "reactivity_0001": [0.25, 0.5],
    })
    source = {"sha256": "a" * 64, "size_bytes": 1234}
    manifest = {
        "source_file_sha256": source["sha256"],
        "source_file_size_bytes": source["size_bytes"],
        "cohort_sha256": hashlib.sha256(b"ACGU\nUGCA").hexdigest(),
        "cohort_data_sha256": hashlib.sha256(CANONICAL_CSV.encode()).hexdigest(),
        "cohort_data_sha256_columns": COLUMNS,
        "filtered_rows": 2,
        "filtered_unique_sequences": 2,
        "sample_seed": 42,
        "run_mode": "development",
        "reportable": False,
    }
    quality = {
        "valid_reactivity_targets": 2,
        "experiment_type_rows": {"DMS_MaP": 1, "2A3_MaP": 1},
    }
    return frame, source, manifest, quality


def test_archived_serialization_contract_and_matching_source(evidence):
    frame, source, manifest, quality = evidence
    assert cohort_data_sha256(frame, COLUMNS) == hashlib.sha256(CANONICAL_CSV.encode()).hexdigest()
    result = compare_archive(frame, source, manifest, quality)
    assert result["status"] == "source_and_cohort_match"
    assert result["data_version_action"] == "no_data_version_rerun_needed"
    assert all(result["checks"].values())


def test_error_field_change_does_not_imply_model_retraining(evidence):
    frame, source, manifest, quality = evidence
    frame["reactivity_error_0001"] = [7.0, 8.0]
    changed_source = {"sha256": "b" * 64, "size_bytes": 1500}
    result = compare_archive(frame, changed_source, manifest, quality)
    assert result["checks"]["source_sha256"] is False
    assert result["checks"]["cohort_data_sha256"] is True
    assert result["status"] == "training_values_match_source_unverified_or_different"


@pytest.mark.parametrize("changed_value", [0.75, float("nan")])
def test_target_change_cannot_be_certified_by_sequence_identity(evidence, changed_value):
    frame, source, manifest, quality = evidence
    frame.loc[0, "reactivity_0001"] = changed_value
    result = compare_archive(frame, source, manifest, quality)
    assert result["checks"]["cohort_sha256"] is True
    assert result["checks"]["cohort_data_sha256"] is False
    assert result["data_version_action"] == "rerun_required_for_current_snapshot_claim"


def test_legacy_sequence_only_hash_is_insufficient(evidence):
    frame, source, manifest, quality = evidence
    for field in ("source_file_sha256", "source_file_size_bytes", "cohort_data_sha256", "cohort_data_sha256_columns"):
        del manifest[field]
    result = compare_archive(frame, source, manifest, quality)
    assert result["status"] == "insufficient_provenance"
    assert result["checks"]["source_sha256"] is None


def test_partial_column_hash_cannot_certify_changed_targets(evidence):
    frame, source, manifest, quality = evidence
    manifest["cohort_data_sha256_columns"] = ["sequence"]
    manifest["cohort_data_sha256"] = cohort_data_sha256(frame, ["sequence"])
    frame.loc[0, "reactivity_0001"] = 0.75
    result = compare_archive(frame, source, manifest, quality)
    assert result["checks"]["source_sha256"] is True
    assert result["checks"]["cohort_sha256"] is True
    assert result["checks"]["cohort_data_sha256"] is None
    assert result["status"] == "insufficient_provenance"


def test_quality_filter_changes_reconstructed_cohort(tmp_path, evidence):
    frame, source, manifest, quality = evidence
    frame.loc[0, "SN_filter"] = 0
    data_path = tmp_path / "train_data.csv"
    frame.to_csv(data_path, index=False)
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (archive / "data_quality_report.json").write_text(json.dumps(quality), encoding="utf-8")
    report = audit_source(data_path, [archive], chunk_size=1)
    result = report["archives"]["archive"]
    assert result["observed"]["unique_sequences"] == 1
    assert result["status"] == "different_cohort"
    assert result["checks"]["cohort_sha256"] is False
    assert "path" not in report["source"]
