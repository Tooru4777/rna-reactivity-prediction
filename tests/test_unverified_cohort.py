from collections import Counter
import hashlib

import pytest

from experiments import reconstruct_unverified_cohort as candidate


def test_quality_order_uses_first_eligible_occurrences():
    all_sequences = ["AAAA", "CCCC", "GGGG", "UUUU"]
    counts = Counter({"CCCC": 2, "UUUU": 1})
    private, summary = candidate.candidate_members(all_sequences, counts, requested=2, seed=42)
    assert private["sample_before_quality"]["sampled_sequences"] == ["AAAA", "UUUU"]
    assert private["quality_before_sample"]["retained_sequences"] == ["CCCC", "UUUU"]
    assert summary["sample_before_quality"]["retained_unique_sequences"] == 1
    assert summary["quality_before_sample"]["eligible_profiles"] == 3
    assert not any(s["original_membership_verified"] for s in summary.values())

    # AAAA occurs first in the raw file but qualifies only after CCCC.
    _, summary = candidate.candidate_members(
        ["AAAA", "CCCC", "GGGG"], Counter({"CCCC": 2, "AAAA": 1, "GGGG": 1}), requested=2, seed=42,
    )
    expected = hashlib.sha256(b"CCCC\nGGGG").hexdigest()
    assert summary["quality_before_sample"]["candidate_cohort_sha256"] == expected


def test_insufficient_population_is_not_silently_resampled():
    with pytest.raises(ValueError, match="Insufficient"):
        candidate.candidate_members(["AAAA", "CCCC"], Counter({"AAAA": 1}), requested=2)


def test_metadata_only_reconstruction_never_certifies_history(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    source.write_text("sequence,SN_filter,reactivity_0001\nAAAA,0,invalid\nCCCC,1,invalid\nAAAA,1,invalid\nCCCC,1,invalid\nGGGG,1,invalid\n")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    original = candidate.pd.read_csv
    def reader(*args, **kwargs):
        assert kwargs["usecols"] == ["sequence", "SN_filter"]
        return original(*args, **kwargs)
    monkeypatch.setattr(candidate.pd, "read_csv", reader)
    private, receipt = candidate.reconstruct(source, digest, requested=2, chunk_size=1)
    assert len(private["quality_before_sample"]["retained_sequences"]) == 2
    assert receipt["source_rows"] == 5
    assert receipt["reactivity_columns_parsed"] is False
    assert receipt["original_source_snapshot_verified"] is False
    assert receipt["original_membership_verified"] is False
    assert receipt["history_complete"] is False
    assert receipt["final_test_access_allowed"] is False


def test_wrong_source_stops_before_parsing(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    source.write_text("sequence,SN_filter\nAAAA,1\n")
    monkeypatch.setattr(candidate.pd, "read_csv", lambda *a, **k: pytest.fail("No parsing allowed"))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        candidate.reconstruct(source, "0" * 64)
