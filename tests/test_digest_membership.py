import copy
import hashlib

import pytest

from experiments.recover_digest_membership import validate_members, recover


def references():
    members = ["ACGU", "AAAA"]
    digests = sorted(hashlib.sha256(s.encode()).hexdigest() for s in members)
    run = {"source_file_sha256": "a" * 64, "source_file_size_bytes": 123, "filtered_unique_sequences": 2, "filtered_rows": 3, "sample_seed": 42, "cohort_sha256": hashlib.sha256("\n".join(sorted(members)).encode()).hexdigest()}
    sim = {"source_sha256": "a" * 64, "preprocessing": {"filtered_unique_sequences": 2, "filtered_rows": 3, "sample_seed": 42, "source_size_bytes": 123}, "cohort_sha256": hashlib.sha256("\n".join(digests).encode()).hexdigest(), "assignments": {d: {"partition": "train"} for d in digests}}
    return run, sim


def test_full_set_matches_both_distinct_hash_definitions():
    run, sim = references()
    assert run["cohort_sha256"] != sim["cohort_sha256"]
    assert validate_members(["CCCC", "AAAA", "ACGU", "AAAA"], run, sim) == ["AAAA", "ACGU"]


@pytest.mark.parametrize("field", ["source_sha256", "cohort_sha256", "assignments", "preprocessing"])
def test_inconsistent_references_fail(field):
    run, sim = references()
    sim = copy.deepcopy(sim)
    if field == "assignments": sim[field] = {}
    elif field == "preprocessing": sim[field]["filtered_rows"] = 4
    else: sim[field] = "0" * 64
    with pytest.raises(ValueError):
        validate_members(["AAAA", "ACGU"], run, sim)


def test_missing_member_does_not_pass_by_count_or_partial_overlap():
    run, sim = references()
    with pytest.raises(ValueError, match="every archived member"):
        validate_members(["AAAA", "CCCC"], run, sim)


def test_wrong_raw_sequence_fingerprint_fails():
    run, sim = references()
    run["cohort_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Raw-sequence"):
        validate_members(["AAAA", "ACGU"], run, sim)


def test_catalogue_does_not_supply_historical_targets_or_quality(tmp_path, monkeypatch):
    import json
    from experiments import recover_digest_membership as module
    run, sim = references()
    catalogue = tmp_path / "catalogue.csv"
    catalogue.write_text("sequence,SN_filter,reactivity_0001\nAAAA,0,invalid\nACGU,unknown,invalid\n")
    run_path, sim_path = tmp_path / "run.json", tmp_path / "sim.json"
    run_path.write_text(json.dumps(run)); sim_path.write_text(json.dumps(sim))
    original = module.pd.read_csv
    def reader(*args, **kwargs):
        assert kwargs["usecols"] == ["sequence"]
        return original(*args, **kwargs)
    monkeypatch.setattr(module.pd, "read_csv", reader)
    private, receipt = recover(catalogue, run_path, sim_path, chunk_size=1)
    assert private["sequences"] == ["AAAA", "ACGU"]
    assert receipt["historical_profile_values_replayed"] is False
    assert receipt["final_test_access_allowed"] is False
