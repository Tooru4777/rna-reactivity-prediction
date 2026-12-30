"""Join metadata and exclusion evidence for synthetic engineering fixtures only.

This is not a production final-cohort builder. It never approves history, applies
formal sample/cluster floors, writes an eligible final manifest or unlocks data.
"""

import re

from .final_test_metadata import scan_metadata
from . import final_test_search_receipts as receipts


RANKING_PREFIX = "rna-final-2026-11-08-v1\n20261108\n"
FORMAL_TAKE = 1000


def fasta_bytes(sequences):
    """Canonical metadata-only FASTA bytes, anchored independently of receipts."""
    members = {}
    for sequence in sequences:
        if not isinstance(sequence, str) or not re.fullmatch(r"[ACGU]{1,206}", sequence):
            raise ValueError("Noncanonical fixture RNA")
        members[receipts.sha256(sequence.encode())] = sequence
    if not members:
        raise ValueError("Fixture FASTA must be nonempty")
    return "".join(f">{d}\n{members[d]}\n" for d in sorted(members)).encode()


def sequence_sort_key(sequence):
    return (receipts.sha256((RANKING_PREFIX + sequence).encode("utf-8")), receipts.sha256(sequence.encode("utf-8")))


def select_synthetic_profiles(source, *, expected_source, development_sequences,
                              exclusion_bundle, expected_bundle_sha256,
                              synthetic_take, tool_pin=receipts.FROZEN_TOOL,
                              chunk_size=8192):
    """Re-read metadata, verify both searches, exclude, rank, and retain profiles.

    The small synthetic_take is an explicit fixture parameter, not a change to
    the frozen 1,000-RNA design. There is deliberately no unlock/history override.
    No caller-supplied validation-summary dictionary is trusted instead of raw
    search artifacts. All FASTA pins are regenerated from the verified inputs.
    """
    if type(synthetic_take) is not int or synthetic_take <= 0:
        raise ValueError("synthetic_take must be a positive integer")
    if not isinstance(expected_source, dict) or set(expected_source) != {"sha256", "size_bytes"}:
        raise ValueError("Explicit source SHA-256 and size are required")
    if not isinstance(development_sequences, (list, tuple, set)):
        raise ValueError("Provide an explicit synthetic development roster")
    development_fasta = fasta_bytes(development_sequences)
    if len(set(development_sequences)) != len(development_sequences):
        raise ValueError("Duplicate development members")
    development = set(development_sequences)
    profiles, scan = scan_metadata(source, expected_sha256=expected_source["sha256"],
                                   expected_size_bytes=expected_source["size_bytes"],
                                   chunk_size=chunk_size)
    candidates = {p.sequence for p in profiles}
    candidate_fasta = fasta_bytes(candidates)
    search = receipts.validate_bundle(
        exclusion_bundle, expected_bundle_sha256=expected_bundle_sha256,
        expected_fasta_hashes={"candidates": receipts.sha256(candidate_fasta),
                               "development": receipts.sha256(development_fasta)},
        tool_pin=tool_pin,
    )
    if search["stage"] != "exclusion":
        raise ValueError("Selection requires the complete exclusion search pair")
    by_digest = {receipts.sha256(s.encode()): s for s in candidates}
    exact = {receipts.sha256(s.encode()) for s in candidates & development}
    similar = set(search["excluded_candidate_digests"])
    excluded = exact | similar
    survivors = sorted((s for d, s in by_digest.items() if d not in excluded), key=sequence_sort_key)
    if len(survivors) < synthetic_take:
        raise ValueError("Insufficient surviving RNAs; no replacement or threshold relaxation")
    selected = survivors[:synthetic_take]
    selected_set = set(selected)
    selected_profiles = [
        {"source_sha256": scan["source"]["sha256"], "row_ordinal": p.row_ordinal,
         "sequence_sha256": receipts.sha256(p.sequence.encode()),
         "sequence_id": p.sequence_id, "experiment_type": p.experiment_type}
        for p in profiles if p.sequence in selected_set
    ]
    return {
        "schema_version": 1, "scope": "synthetic_fixture_only",
        "protocol_id": receipts.PROTOCOL_ID, "source": scan["source"],
        "metadata_scan_receipt": scan, "search_receipt_sha256": search["receipt_sha256"],
        "frozen_tool_pin_verified": search["frozen_tool_pin_verified"],
        "ranking_prefix": RANKING_PREFIX, "synthetic_take": synthetic_take,
        "formal_take_required": FORMAL_TAKE,
        "exclusion_counts": {"exact_unique": len(exact), "search_unique": len(similar),
                             "overlap_unique": len(exact & similar), "union_unique": len(excluded)},
        "exact_exclusion_ledger": [{"candidate": d, "development": d, "reason": "exact_sequence_overlap"} for d in sorted(exact)],
        "similarity_exclusion_ledger": search["exclusion_ledger"],
        "excluded_candidate_digests": sorted(excluded),
        "ranked_survivor_digests": [receipts.sha256(s.encode()) for s in survivors],
        "selected_sequence_digests": [receipts.sha256(s.encode()) for s in selected],
        "selected_profiles": selected_profiles,
        "reactivity_columns_parsed": False, "history_complete": False,
        "formal_size_and_cluster_floors_checked": False,
        "eligible_final_manifest_created": False, "final_test_access_allowed": False,
    }
