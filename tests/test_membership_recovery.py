"""Metadata-only recovery must not certify wrong cohorts or parse targets."""

import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from experiments import recover_development_membership as recovery


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / "train_data.csv"
    source.write_text(
        "sequence,SN_filter,reactivity_0001\n"
        "AAAA,1,not-a-target-to-parse\n"
        "CCCC,0,invalid\n"
        "GGGG,1,invalid\n"
        "AAAA,1,invalid\n"
        "UUUU,1,invalid\n"
        "GGGG,0,invalid\n", encoding="utf-8", newline="\n",
    )
    archive = tmp_path / "archive"
    archive.mkdir()
    manifest = {
        "sample_seed": 42, "filtered_unique_sequences": 2, "filtered_rows": 3,
        "cohort_sha256": hashlib.sha256(b"AAAA\nUUUU").hexdigest(),
    }
    (archive / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return source, archive, manifest


@pytest.mark.parametrize("zipped", [False, True])
def test_recovers_same_members_and_source_bytes_from_csv_or_zip(inputs, tmp_path, monkeypatch, zipped):
    source, archive, _ = inputs
    expected_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if zipped:
        zipped_source = tmp_path / "source.zip"
        with zipfile.ZipFile(zipped_source, "w") as handle:
            handle.write(source, "OLD/train_data.csv")
        source = zipped_source
    original_read_csv = recovery.pd.read_csv
    calls = []

    def metadata_reader(*args, **kwargs):
        calls.append(kwargs["usecols"])
        assert kwargs["usecols"] == ["sequence", "SN_filter"]
        return original_read_csv(*args, **kwargs)

    monkeypatch.setattr(recovery.pd, "read_csv", metadata_reader)
    private, receipt = recovery.recover_membership(source, [archive], chunk_size=2)
    assert calls
    assert private["sequences"] == ["AAAA", "UUUU"]
    assert receipt["eligible_profiles"] == 3
    assert receipt["source_rows"] == 6
    assert receipt["source"]["sha256"] == expected_sha
    assert receipt["membership_recovered"] is True
    assert receipt["history_complete"] is False
    assert receipt["final_test_access_allowed"] is False
    assert receipt["reactivity_columns_parsed"] is False


def test_reference_source_mismatch_fails_before_metadata_parsing(inputs, monkeypatch):
    source, archive, manifest = inputs
    manifest["source_file_sha256"] = "0" * 64
    (archive / "run_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(recovery.pd, "read_csv", lambda *a, **k: pytest.fail("Must reject source first"))
    with pytest.raises(ValueError, match="Source fingerprint"):
        recovery.recover_membership(source, [archive])


def test_wrong_membership_emits_failed_receipt_without_new_private_output(inputs, tmp_path):
    source, archive, manifest = inputs
    manifest["cohort_sha256"] = "0" * 64
    (archive / "run_manifest.json").write_text(json.dumps(manifest))
    private = tmp_path / "private.json"
    receipt = tmp_path / "receipt.json"
    status = recovery.main([
        "--source", str(source), "--archives", str(archive),
        "--private-output", str(private), "--receipt", str(receipt),
    ])
    assert status == 1
    assert not private.exists()
    assert json.loads(receipt.read_text())["membership_recovered"] is False


def test_profile_count_mismatch_is_not_certified_by_sequence_hash(inputs):
    source, archive, manifest = inputs
    manifest["filtered_rows"] = 4
    (archive / "run_manifest.json").write_text(json.dumps(manifest))
    _, receipt = recovery.recover_membership(source, [archive])
    assert receipt["checks"]["archive"]["cohort_sha256"] is True
    assert receipt["checks"]["archive"]["eligible_profiles"] is False
    assert receipt["membership_recovered"] is False


def test_ambiguous_zip_is_rejected(tmp_path):
    source = tmp_path / "two-sources.zip"
    with zipfile.ZipFile(source, "w") as handle:
        handle.writestr("train_data.csv", "sequence,SN_filter\nAAAA,1\n")
        handle.writestr("OLD/train_data.csv", "sequence,SN_filter\nCCCC,1\n")
    with pytest.raises(ValueError, match="exactly one"):
        recovery.source_fingerprint(source)


def test_private_membership_cannot_overwrite_public_receipt(inputs, tmp_path):
    source, archive, _ = inputs
    same_path = tmp_path / "both.json"
    with pytest.raises(SystemExit) as error:
        recovery.main([
            "--source", str(source), "--archives", str(archive),
            "--private-output", str(same_path), "--receipt", str(same_path),
        ])
    assert error.value.code == 2
    assert not same_path.exists()
