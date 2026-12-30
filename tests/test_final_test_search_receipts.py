"""Adversarial receipt cases; these fixtures do not execute MMseqs2."""

import itertools
import json
from pathlib import Path

import pytest

from src import final_test_search_receipts as receipts


def artifact(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": name, "sha256": receipts.sha256(data), "size_bytes": len(data)}


def fasta(root, role, sequences):
    members = {receipts.sha256(s.encode()): s for s in sequences}
    data = "".join(f">{d}\n{members[d]}\n" for d in sorted(members)).encode()
    return artifact(root, role + ".fasta", data)


def make_bundle(root, stage="exclusion", role_sequences=None):
    if role_sequences is None:
        role_sequences = {"candidates": ["GGGG"], "development": ["AAAA"]} if stage == "exclusion" else {"train": ["AAAA"], "cv": ["CCCC"], "test": ["GGGG"], "development": ["AAAA", "CCCC"]}
    root.mkdir(parents=True, exist_ok=True)
    fastas = {r: fasta(root, r, s) for r, s in role_sequences.items()}
    tool = artifact(root, "tool/mmseqs", b"fixture only; never executed")
    pin = ("fixture-version", tool["sha256"])
    execute = lambda a: root.resolve().as_posix() + "/" + a["path"]
    success = {"status": "completed", "returncode": 0, "timed_out": False}
    version = {**success, "argv": [execute(tool), "version"], "stdout": artifact(root, "version.stdout", b"fixture-version\n"), "stderr": artifact(root, "version.stderr", b"")}
    searches = []
    for query, target in receipts.required_directions(stage):
        label = query + "_to_" + target
        hits = artifact(root, label + ".tsv", b"")
        temporary = label + "_fresh_db"
        searches.append({**success, "query_role": query, "target_role": target, "query_fasta_sha256": fastas[query]["sha256"], "target_fasta_sha256": fastas[target]["sha256"], "temporary_path": temporary, "fresh_databases": True, "hits": hits, "hit_count": 0, "stdout": artifact(root, label + ".stdout", b""), "stderr": artifact(root, label + ".stderr", b""), "argv": receipts.search_argv(execute(tool), execute(fastas[query]), execute(fastas[target]), execute(hits), root.resolve().as_posix() + "/" + temporary, len(role_sequences[target]))})
    bundle = {"schema_version": 1, "protocol_id": receipts.PROTOCOL_ID, "stage": stage, "execution_root": root.resolve().as_posix(), "tool": {"version": pin[0], "binary": tool, "version_command": version}, "fastas": fastas, "searches": searches}
    return bundle, {r: a["sha256"] for r, a in fastas.items()}, pin


def validate(root, bundle, pins, tool_pin):
    path = root / "receipt.json"
    raw = receipts.json_bytes(bundle)
    path.write_bytes(raw)
    return receipts.validate_bundle(path, expected_bundle_sha256=receipts.sha256(raw), expected_fasta_hashes=pins, tool_pin=tool_pin)


@pytest.mark.parametrize("stage, count", [("exclusion", 2), ("boundary", 8)])
def test_empty_tsv_needs_complete_successful_evidence_and_never_unlocks(tmp_path, stage, count):
    b, p, t = make_bundle(tmp_path, stage)
    result = validate(tmp_path, b, p, t)
    assert len(result["directions"]) == count
    assert result["receipt_consistency_verified"] is True
    assert result["frozen_tool_pin_verified"] is False
    assert result["history_complete"] is False
    assert result["final_test_access_allowed"] is False


def test_real_default_pin_rejects_fixture_binary(tmp_path):
    b, p, t = make_bundle(tmp_path)
    with pytest.raises(ValueError, match="Pinned tool"):
        validate(tmp_path, b, p, receipts.FROZEN_TOOL)


@pytest.mark.parametrize("change", ["missing_reverse", "duplicate", "wrong_binding", "changed_strand", "extra_option", "missing_max_seqs", "reused_database", "reused_tsv"])
def test_direction_and_command_tampering_fails(tmp_path, change):
    b, p, t = make_bundle(tmp_path)
    first, second = b["searches"]
    if change == "missing_reverse": b["searches"].pop()
    elif change == "duplicate": b["searches"][1] = dict(first)
    elif change == "wrong_binding": second["query_fasta_sha256"] = first["query_fasta_sha256"]
    elif change == "changed_strand": first["argv"][first["argv"].index("--strand") + 1] = "0"
    elif change == "extra_option": first["argv"] += ["--strand", "0"]
    elif change == "missing_max_seqs": first["argv"] = first["argv"][:-2]
    elif change == "reused_database": second["temporary_path"] = first["temporary_path"]
    elif change == "reused_tsv": second["hits"] = dict(first["hits"])
    with pytest.raises(ValueError): validate(tmp_path, b, p, t)


@pytest.mark.parametrize("field", ["stdout", "stderr", "hits"])
def test_missing_artifact_never_counts_as_zero_hits(tmp_path, field):
    b, p, t = make_bundle(tmp_path)
    (tmp_path / b["searches"][1][field]["path"]).unlink()
    with pytest.raises(ValueError, match="Missing artifact"): validate(tmp_path, b, p, t)


@pytest.mark.parametrize("failure", ["nonzero", "missing_exit", "bool_exit", "timeout", "oom", "version"])
def test_execution_failure_is_not_overridden_by_empty_tsv(tmp_path, failure):
    b, p, t = make_bundle(tmp_path)
    first = b["searches"][0]
    if failure == "nonzero": first["returncode"] = 1
    elif failure == "missing_exit": first.pop("returncode")
    elif failure == "bool_exit": first["returncode"] = False
    elif failure == "timeout": first["timed_out"] = True
    elif failure == "oom": first["stderr"] = artifact(tmp_path, "oom.stderr", b"Out of memory\n")
    elif failure == "version": b["tool"]["version_command"]["stdout"] = artifact(tmp_path, "wrong.version", b"wrong-version\n")
    with pytest.raises(ValueError): validate(tmp_path, b, p, t)


def test_external_receipt_pin_detects_rewritten_manifest(tmp_path):
    b, p, t = make_bundle(tmp_path)
    raw = receipts.json_bytes(b); path = tmp_path / "receipt.json"
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="receipt SHA"):
        receipts.validate_bundle(path, expected_bundle_sha256=receipts.sha256(raw), expected_fasta_hashes=p, tool_pin=t)


def test_changed_fasta_even_with_new_artifact_hash_fails_external_anchor(tmp_path):
    b, p, t = make_bundle(tmp_path)
    b["fastas"]["candidates"] = fasta(tmp_path, "candidates", ["UUUU"])
    with pytest.raises(ValueError, match="caller-anchored"): validate(tmp_path, b, p, t)


@pytest.mark.parametrize("text", [b"\n", b">invalid\nACGU\n", b"", b">" + b"a" * 64 + b"\nACGU\n"])
def test_malformed_fasta_cannot_pass_by_updating_hashes(tmp_path, text):
    b, p, t = make_bundle(tmp_path)
    b["fastas"]["candidates"] = artifact(tmp_path, "candidates.fasta", text)
    p["candidates"] = receipts.sha256(text)
    with pytest.raises(ValueError): validate(tmp_path, b, p, t)


def hit_row(query, target, metrics="1\t1\t1\t4\t4\t4"):
    return f"{receipts.sha256(query.encode())}\t{receipts.sha256(target.encode())}\t{metrics}\n".encode()


@pytest.mark.parametrize("metrics", ["nan\t1\t1\t4\t4\t4", "1\tinf\t1\t4\t4\t4", "0.799999\t1\t1\t4\t4\t4", "1\t1\t1\t0\t4\t4", "1\t1\t1\t4\t5\t4", "1\t1\t1\tNaN\t4\t4", "1\t1\t1\t4\t4"])
def test_bad_hit_rows_are_not_silently_discarded(tmp_path, metrics):
    b, p, t = make_bundle(tmp_path)
    b["searches"][0]["hits"] = artifact(tmp_path, b["searches"][0]["hits"]["path"], hit_row("GGGG", "AAAA", metrics))
    b["searches"][0]["hit_count"] = 1
    with pytest.raises(ValueError): validate(tmp_path, b, p, t)


def test_unknown_ids_and_reported_hit_count_fail(tmp_path):
    b, p, t = make_bundle(tmp_path)
    b["searches"][0]["hits"] = artifact(tmp_path, b["searches"][0]["hits"]["path"], hit_row("UUUU", "AAAA"))
    b["searches"][0]["hit_count"] = 1
    with pytest.raises(ValueError, match="FASTA ID"): validate(tmp_path, b, p, t)
    b["searches"][0]["hits"] = artifact(tmp_path, b["searches"][0]["hits"]["path"], hit_row("GGGG", "AAAA"))
    b["searches"][0]["hit_count"] = 0
    with pytest.raises(ValueError, match="hit count"): validate(tmp_path, b, p, t)


def test_exclusion_uses_union_of_both_directions(tmp_path):
    b, p, t = make_bundle(tmp_path, role_sequences={"candidates": ["ACGU", "CCCC"], "development": ["ACGU", "CCCC"]})
    for search, sequence in zip(b["searches"], ["ACGU", "CCCC"]):
        search["hits"] = artifact(tmp_path, search["hits"]["path"], hit_row(sequence, sequence))
        search["hit_count"] = 1
    result = validate(tmp_path, b, p, t)
    assert set(result["excluded_candidate_digests"]) == {receipts.sha256(x.encode()) for x in ["ACGU", "CCCC"]}
    assert len(result["exclusion_ledger"]) == 2


def test_any_returned_boundary_hit_blocks_evaluation(tmp_path):
    b, p, t = make_bundle(tmp_path, "boundary")
    first = b["searches"][0]
    first["hits"] = artifact(tmp_path, first["hits"]["path"], hit_row("GGGG", "AAAA"))
    first["hit_count"] = 1
    with pytest.raises(ValueError, match="cross-boundary"): validate(tmp_path, b, p, t)


def test_exact_overlap_is_detected_even_when_tsv_is_empty(tmp_path):
    b, p, t = make_bundle(tmp_path, "boundary", {"train": ["AAAA"], "cv": ["CCCC"], "test": ["AAAA"], "development": ["AAAA", "CCCC"]})
    with pytest.raises(ValueError, match="Exact sequence overlap"): validate(tmp_path, b, p, t)


def test_max_seqs_depends_on_number_of_targets(tmp_path):
    sequences = ["".join(x) for x in itertools.islice(itertools.product("ACGU", repeat=5), 301)]
    b, p, t = make_bundle(tmp_path, role_sequences={"candidates": ["UUUUUU"], "development": sequences})
    first = b["searches"][0]
    assert first["argv"][-2:] == ["--max-seqs", "301"]
    first["argv"][-1] = "300"
    with pytest.raises(ValueError, match="parameters"): validate(tmp_path, b, p, t)


def test_paths_cannot_escape_bundle(tmp_path):
    b, p, t = make_bundle(tmp_path)
    b["searches"][0]["stdout"]["path"] = "../outside.log"
    with pytest.raises(ValueError, match="within the bundle"): validate(tmp_path, b, p, t)


@pytest.mark.parametrize("field", ["hits", "stdout", "stderr"])
def test_absent_artifact_record_is_a_controlled_rejection(tmp_path, field):
    b, p, t = make_bundle(tmp_path)
    b["searches"][0][field] = None
    with pytest.raises(ValueError, match="Missing result/log"): validate(tmp_path, b, p, t)


def test_changed_raw_bytes_fail_even_when_receipt_is_unchanged(tmp_path):
    b, p, t = make_bundle(tmp_path)
    (tmp_path / b["searches"][0]["hits"]["path"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="size mismatch|SHA-256 mismatch"): validate(tmp_path, b, p, t)


def test_tool_bytes_cannot_be_replaced_by_updating_artifact_digest(tmp_path):
    b, p, t = make_bundle(tmp_path)
    b["tool"]["binary"] = artifact(tmp_path, b["tool"]["binary"]["path"], b"different executable bytes")
    with pytest.raises(ValueError, match="Pinned tool"): validate(tmp_path, b, p, t)


def test_version_stderr_cannot_be_omitted_by_aliasing_stdout(tmp_path):
    b, p, t = make_bundle(tmp_path)
    b["tool"]["version_command"]["stderr"] = dict(b["tool"]["version_command"]["stdout"])
    with pytest.raises(ValueError, match="separate stdout/stderr"): validate(tmp_path, b, p, t)


def test_capture_keeps_partial_timeout_logs_without_fabricating_success(tmp_path, monkeypatch):
    import subprocess
    from experiments import check_synthetic_search_receipts as runner
    def timeout(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 1, output=b"partial stdout", stderr=b"partial stderr")
    monkeypatch.setattr(runner.subprocess, "run", timeout)
    record = runner.capture(tmp_path, ["never-executed"], "timed-out", 1)
    assert record["status"] == "timeout" and record["timed_out"] is True
    assert record["returncode"] is None
    assert (tmp_path / record["stdout"]["path"]).read_bytes() == b"partial stdout"
    assert (tmp_path / record["stderr"]["path"]).read_bytes() == b"partial stderr"


def test_search_pin_matches_frozen_protocol_without_editing_it():
    frozen = json.loads((Path(__file__).parents[1] / "docs/research_freeze_2026-11-08.json").read_text(encoding="utf-8"))
    pin = frozen["similarity"]
    assert receipts.FROZEN_TOOL == (pin["version"], pin["binary_sha256"])
    assert receipts.PROTOCOL_ID == frozen["protocol_id"]
    expected = {"--search-type": "3", "--strand": "1", "-k": "8", "--min-seq-id": "0.8", "-c": "0.8", "--cov-mode": "0", "--alignment-mode": "3", "--seq-id-mode": "0", "-s": "7.5", "--threads": "1", "--mask": "0", "--split-memory-limit": "4G", "--format-output": "query,target,fident,qcov,tcov,alnlen,qlen,tlen"}
    assert dict(zip(receipts.OPTIONS[::2], receipts.OPTIONS[1::2])) == expected
