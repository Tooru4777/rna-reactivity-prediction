"""Metadata/exclusion/ranking integration on tiny synthetic inputs."""

import csv
import json
from pathlib import Path

import pytest

from src import cohort_selection_fixture as selection
from src import final_test_search_receipts as receipts
from tests.test_final_test_search_receipts import make_bundle, artifact, hit_row


ROWS = [
    ["AAAA", "dev", "2A3_MaP", "1", "invalid"],
    ["CCCC", "near", "2A3_MaP", "1", "invalid"],
    ["GGGG", "same", "2A3_MaP", "1", "invalid"],
    ["UUUU", "u", "DMS_MaP", "1", "invalid"],
    ["GGGG", "same", "2A3_MaP", "1", "invalid"],
    ["GGGG", "same", "DMS_MaP", "1", "invalid"],
    ["GGGG", "low", "DMS_MaP", "0", "invalid"],
    ["NNNN", "bad", "DMS_MaP", "1", "invalid"],
    ["UUUU", "u2", "unknown", "1", "invalid"],
]


def source(root, rows):
    path = root / "metadata.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sequence", "sequence_id", "experiment_type", "SN_filter", "reactivity_0001"])
        writer.writerows(rows)
    raw = path.read_bytes()
    return path, {"sha256": receipts.sha256(raw), "size_bytes": len(raw)}


def fixture_inputs(root, rows=ROWS, candidates=None):
    root.mkdir(parents=True, exist_ok=True)
    path, expected = source(root, rows)
    b, _, tool = make_bundle(root, role_sequences={"candidates": candidates or ["AAAA", "CCCC", "GGGG", "UUUU"], "development": ["AAAA"]})
    # Only the reverse search reports CCCC: the integration must use both sides.
    search = b["searches"][1]
    search["hits"] = artifact(root, search["hits"]["path"], hit_row("AAAA", "CCCC"))
    search["hit_count"] = 1
    return path, expected, b, tool


def run(root, path, expected, b, tool, take=2, **kwargs):
    receipt = root / "receipt.json"
    raw = receipts.json_bytes(b)
    receipt.write_bytes(raw)
    return selection.select_synthetic_profiles(path, expected_source=expected,
        development_sequences=["AAAA"], exclusion_bundle=receipt,
        expected_bundle_sha256=receipts.sha256(raw), synthetic_take=take,
        tool_pin=tool, **kwargs)


@pytest.mark.parametrize("chunk_size", [1, 3, 100])
def test_exact_exclusion_reverse_union_and_all_profile_ordinals(tmp_path, chunk_size):
    args = fixture_inputs(tmp_path)
    result = run(tmp_path, *args, chunk_size=chunk_size)
    assert result["exclusion_counts"] == {"exact_unique": 1, "search_unique": 1, "overlap_unique": 0, "union_unique": 2}
    assert result["selected_sequence_digests"] == [receipts.sha256(s.encode()) for s in ["UUUU", "GGGG"]]
    assert [p["row_ordinal"] for p in result["selected_profiles"]] == [2, 3, 4, 5]
    assert len([p for p in result["selected_profiles"] if p["sequence_id"] == "same" and p["experiment_type"] == "2A3_MaP"]) == 2
    assert all(p["source_sha256"] == args[1]["sha256"] for p in result["selected_profiles"])
    assert result["formal_take_required"] == 1000 and result["synthetic_take"] == 2
    for field in ["history_complete", "eligible_final_manifest_created", "final_test_access_allowed", "formal_size_and_cluster_floors_checked", "reactivity_columns_parsed"]:
        assert result[field] is False


def test_csv_order_changes_ordinals_but_not_ranked_rna_selection(tmp_path):
    first = tmp_path / "first"; second = tmp_path / "second"
    a = run(first, *fixture_inputs(first))
    b = run(second, *fixture_inputs(second, rows=list(reversed(ROWS))))
    assert a["selected_sequence_digests"] == b["selected_sequence_digests"]
    assert [p["row_ordinal"] for p in a["selected_profiles"]] != [p["row_ordinal"] for p in b["selected_profiles"]]


def test_target_text_never_changes_the_selection(tmp_path, monkeypatch):
    from src import final_test_metadata
    original = final_test_metadata.pd.read_csv
    def metadata_only(*args, **kwargs):
        assert kwargs["usecols"] == list(final_test_metadata.COLUMNS)
        return original(*args, **kwargs)
    monkeypatch.setattr(final_test_metadata.pd, "read_csv", metadata_only)
    aroot, broot = tmp_path / "a", tmp_path / "b"
    a = run(aroot, *fixture_inputs(aroot))
    changed = [row[:-1] + ["-999999" if i % 2 else "NaN"] for i, row in enumerate(ROWS)]
    b = run(broot, *fixture_inputs(broot, rows=changed))
    assert a["selected_sequence_digests"] == b["selected_sequence_digests"]
    assert a["source"]["sha256"] != b["source"]["sha256"]


def test_search_on_only_a_subset_cannot_be_reused_as_full_pool_evidence(tmp_path):
    args = fixture_inputs(tmp_path, candidates=["CCCC", "GGGG", "UUUU"])
    with pytest.raises(ValueError, match="caller-anchored"):
        run(tmp_path, *args)


def test_missing_reverse_direction_never_returns_selection(tmp_path):
    path, expected, b, tool = fixture_inputs(tmp_path)
    b["searches"].pop()
    with pytest.raises(ValueError, match="directions"):
        run(tmp_path, path, expected, b, tool)


def test_insufficient_survivors_stops_instead_of_backfilling(tmp_path):
    with pytest.raises(ValueError, match="Insufficient surviving"):
        run(tmp_path, *fixture_inputs(tmp_path), take=3)
    assert not (tmp_path / "selection.json").exists()


def test_exact_and_search_exclusions_are_unioned_without_double_counting(tmp_path):
    path, expected, b, tool = fixture_inputs(tmp_path)
    first = b["searches"][0]
    first["hits"] = artifact(tmp_path, first["hits"]["path"], hit_row("AAAA", "AAAA"))
    first["hit_count"] = 1
    result = run(tmp_path, path, expected, b, tool)
    assert result["exclusion_counts"] == {"exact_unique": 1, "search_unique": 2, "overlap_unique": 1, "union_unique": 2}


def test_wrong_source_fingerprint_stops_before_any_selection(tmp_path):
    path, expected, b, tool = fixture_inputs(tmp_path)
    expected["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        run(tmp_path, path, expected, b, tool)


@pytest.mark.parametrize("take", [True, 0, -1, 1.5])
def test_fixture_size_is_explicit_and_validated(tmp_path, take):
    with pytest.raises(ValueError, match="positive integer"):
        run(tmp_path, *fixture_inputs(tmp_path), take=take)


def test_protocol_rank_order_and_small_fixture_cutoff(tmp_path):
    args = fixture_inputs(tmp_path)
    result = run(tmp_path, *args, take=1)
    assert result["selected_sequence_digests"] == [receipts.sha256(b"UUUU")]
    assert [p["row_ordinal"] for p in result["selected_profiles"]] == [3]
    frozen = json.loads((Path(__file__).parents[1] / "docs/research_freeze_2026-11-08.json").read_text(encoding="utf-8"))
    assert selection.RANKING_PREFIX == frozen["cohort_design"]["sequence_ranking_prefix"]
    assert selection.FORMAL_TAKE == frozen["cohort_design"]["unique_sequences"]
    assert sorted(["AAAA", "CCCC", "GGGG", "UUUU"], key=selection.sequence_sort_key) == ["UUUU", "GGGG", "CCCC", "AAAA"]
