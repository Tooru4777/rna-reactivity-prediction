import hashlib
import json
from pathlib import Path

import pytest

from src import synthetic_test_clusters as clusters
from src import final_test_search_receipts as receipts
from tests.test_final_test_search_receipts import make_bundle, artifact


A, B, C, D = [f"{i:064x}" for i in range(1, 5)]


def test_one_way_transitive_chain_and_orphan_singleton():
    result = clusters.connected_components([A, B, C, D], [(A, B), (C, B), (A, A)])
    expected = hashlib.sha256((A + "\n" + B + "\n" + C + "\n").encode()).hexdigest()
    assert result["assignments"][A] == result["assignments"][B] == result["assignments"][C] == expected
    assert result["assignments"][D] == hashlib.sha256((D + "\n").encode()).hexdigest()
    assert sorted(len(c["members"]) for c in result["components"]) == [1, 3]
    assert expected != hashlib.sha256("\n".join([A, B, C]).encode()).hexdigest()


def test_order_reverse_duplicates_and_self_hits_do_not_change_components():
    first = clusters.connected_components([A, B, C, D], [(A, B), (B, C)])
    second = clusters.connected_components([D, C, A, B], [(C, B), (B, A), (A, B), (B, B), (D, D)])
    assert first == second


@pytest.mark.parametrize("pairs", [[], [(A, A), (B, B), (C, C)]])
def test_empty_or_only_self_hits_keep_every_member_as_singleton(pairs):
    result = clusters.connected_components([A, B, C, D], pairs)
    assert len(result["components"]) == 4
    assert all(len(c["members"]) == 1 for c in result["components"])
    assert set(result["assignments"]) == {A, B, C, D}


@pytest.mark.parametrize("members, pairs", [([], []), ([A, A], []), (["invalid"], []), (["A" * 64], []), ([A], [(A, B)]), ([A], [(A,)]), ([A], [A])])
def test_missing_duplicate_unknown_or_malformed_members_fail(members, pairs):
    with pytest.raises(ValueError): clusters.connected_components(members, pairs)


def test_merging_changes_only_the_component_membership_id():
    first = clusters.connected_components([A, B, C, D], [(A, B)])
    second = clusters.connected_components([A, B, C, D], [(A, B), (C, B)])
    assert first["assignments"][A] != second["assignments"][A]
    assert first["assignments"][D] == second["assignments"][D]


SEQUENCES = ["AAAAAAAAAA", "CAAAAAAAAA", "CCAAAAAAAA", "GGGGGGGGGG"]


def fixture_input(root, rows=True):
    b, _, pin = make_bundle(root, stage="clustering", role_sequences={"test": SEQUENCES})
    search = b["searches"][0]
    if rows:
        digests = [receipts.sha256(s.encode()) for s in SEQUENCES]
        pairs = [(digests[0], digests[1]), (digests[2], digests[1]), (digests[0], digests[0])]
        data = "".join(f"{a}\t{z}\t0.9\t1\t1\t10\t10\t10\n" for a, z in pairs).encode()
        search["hits"] = artifact(root, search["hits"]["path"], data)
        search["hit_count"] = len(pairs)
    return b, pin


def validate(root, b, pin, sequences=SEQUENCES):
    path = root / "receipt.json"
    path.write_bytes(receipts.json_bytes(b))
    return clusters.build_synthetic_clusters(sequences, clustering_bundle=path,
        expected_bundle_sha256=receipts.sha256(path.read_bytes()), tool_pin=pin)


def test_raw_all_vs_all_receipt_is_validated_and_never_unlocks(tmp_path):
    b, pin = fixture_input(tmp_path)
    result = validate(tmp_path, b, pin)
    assert result["cluster_count"] == 2 and result["singleton_count"] == 1
    assert result["cluster_size_distribution"] == {"1": 1, "3": 1}
    assert result["raw_hit_count"] == 3 and result["self_hit_count"] == 1
    assert result["undirected_nonself_edges"] == 2
    for field in ["history_complete", "eligible_final_manifest_created", "final_test_access_allowed", "formal_size_and_cluster_floors_checked", "frozen_tool_pin_verified"]:
        assert result[field] is False
    assert result["formal_min_clusters_required"] == 100


def test_complete_member_roster_not_just_ids_appearing_in_hits(tmp_path):
    b, pin = fixture_input(tmp_path, rows=False)
    result = validate(tmp_path, b, pin)
    assert result["cluster_count"] == result["singleton_count"] == 4
    assert result["raw_hit_count"] == 0


def test_subset_of_selected_members_cannot_reuse_full_receipt(tmp_path):
    b, pin = fixture_input(tmp_path)
    with pytest.raises(ValueError, match="caller-anchored"):
        validate(tmp_path, b, pin, sequences=SEQUENCES[:3])


def test_duplicate_selected_rna_is_rejected(tmp_path):
    b, pin = fixture_input(tmp_path)
    with pytest.raises(ValueError, match="Duplicate selected"):
        validate(tmp_path, b, pin, sequences=SEQUENCES + [SEQUENCES[0]])


@pytest.mark.parametrize("failure", ["missing_tsv", "unknown_id", "nan_metric", "wrong_stage", "wrong_command"])
def test_bad_raw_evidence_cannot_become_cluster_assignments(tmp_path, failure):
    b, pin = fixture_input(tmp_path)
    search = b["searches"][0]
    if failure == "missing_tsv": (tmp_path / search["hits"]["path"]).unlink()
    elif failure == "wrong_stage": b["stage"] = "boundary"
    elif failure == "wrong_command": search["argv"][search["argv"].index("--strand") + 1] = "0"
    else:
        q = "f" * 64 if failure == "unknown_id" else receipts.sha256(SEQUENCES[0].encode())
        t = receipts.sha256(SEQUENCES[1].encode())
        metric = "nan" if failure == "nan_metric" else "0.9"
        search["hits"] = artifact(tmp_path, search["hits"]["path"], f"{q}\t{t}\t{metric}\t1\t1\t10\t10\t10\n".encode())
        search["hit_count"] = 1
    with pytest.raises(ValueError): validate(tmp_path, b, pin)


def test_frozen_cluster_floor_and_lf_definition_remain_separate_from_legacy_ids():
    frozen = json.loads((Path(__file__).parents[1] / "docs/research_freeze_2026-11-08.json").read_text(encoding="utf-8"))
    assert clusters.FORMAL_MIN_CLUSTERS == frozen["cohort_design"]["min_test_similarity_clusters"]
    assert "each followed by one LF" in frozen["similarity"]["cluster_id"]
