"""Frozen-protocol connected components for synthetic engineering fixtures.

Legacy development cluster IDs intentionally remain unchanged. These IDs hash
each sorted member digest followed by LF, including the final member's LF.
"""

from collections import Counter
import re

from .cohort_selection_fixture import fasta_bytes
from . import final_test_search_receipts as receipts


FORMAL_MIN_CLUSTERS = 100


def connected_components(member_digests, directed_pairs):
    """Include every member, union either hit direction and ignore self-edges."""
    if not isinstance(member_digests, (list, tuple, set)) or not member_digests:
        raise ValueError("Provide a nonempty member roster")
    members = list(member_digests)
    if any(not isinstance(d, str) or not re.fullmatch(r"[0-9a-f]{64}", d) for d in members):
        raise ValueError("Invalid complete member digest")
    if len(set(members)) != len(members):
        raise ValueError("Duplicate member digest")
    adjacency = {d: set() for d in members}
    for pair in directed_pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Malformed directed hit pair")
        query, target = pair
        if query not in adjacency or target not in adjacency:
            raise ValueError("Unknown hit member; no edge may be silently discarded")
        if query != target:
            adjacency[query].add(target)
            adjacency[target].add(query)
    visited, components = set(), []
    for start in sorted(adjacency):
        if start in visited:
            continue
        pending, component = [start], []
        visited.add(start)
        while pending:
            node = pending.pop()
            component.append(node)
            for neighbor in sorted(adjacency[node]):
                if neighbor not in visited:
                    visited.add(neighbor)
                    pending.append(neighbor)
        component.sort()
        cluster_id = receipts.sha256("".join(d + "\n" for d in component).encode("utf-8"))
        components.append({"cluster_id": cluster_id, "members": component})
    components.sort(key=lambda item: item["cluster_id"])
    assignments = {d: c["cluster_id"] for c in components for d in c["members"]}
    return {"components": components, "assignments": dict(sorted(assignments.items()))}


def build_synthetic_clusters(selected_sequences, *, clustering_bundle,
                             expected_bundle_sha256, tool_pin=receipts.FROZEN_TOOL):
    """Revalidate original all-vs-all evidence before constructing fixture groups."""
    if not isinstance(selected_sequences, (list, tuple, set)):
        raise ValueError("Provide explicit selected fixture sequences")
    fasta = fasta_bytes(selected_sequences)
    if len(set(selected_sequences)) != len(selected_sequences):
        raise ValueError("Duplicate selected RNA")
    audit = receipts.validate_bundle(clustering_bundle,
        expected_bundle_sha256=expected_bundle_sha256,
        expected_fasta_hashes={"test": receipts.sha256(fasta)}, tool_pin=tool_pin)
    if audit["stage"] != "clustering":
        raise ValueError("Canonical test clusters require test all-vs-all evidence")
    members = [receipts.sha256(s.encode()) for s in selected_sequences]
    pairs = [(hit["query"], hit["target"]) for hit in audit["within_test_hits"]]
    graph = connected_components(members, pairs)
    unique_edges = {tuple(sorted((a, b))) for a, b in pairs if a != b}
    sizes = [len(c["members"]) for c in graph["components"]]
    return {"schema_version": 1, "scope": "synthetic_fixture_only",
        "protocol_id": receipts.PROTOCOL_ID, "search_receipt_sha256": audit["receipt_sha256"],
        "frozen_tool_pin_verified": audit["frozen_tool_pin_verified"],
        "member_count": len(members), "raw_hit_count": len(pairs),
        "self_hit_count": sum(a == b for a, b in pairs),
        "undirected_nonself_edges": len(unique_edges), **graph,
        "cluster_count": len(sizes), "singleton_count": sum(s == 1 for s in sizes),
        "cluster_size_distribution": {str(k): v for k, v in sorted(Counter(sizes).items())},
        "cluster_id_definition": "sha256(UTF8(concatenation of sorted member digests, each followed by LF))",
        "synthetic_assignment_sha256": receipts.sha256(receipts.json_bytes(graph["assignments"])),
        "synthetic_assignment_hash_definition": "SHA-256 of canonical assignment-object JSON bytes",
        "formal_min_clusters_required": FORMAL_MIN_CLUSTERS,
        "formal_size_and_cluster_floors_checked": False,
        "history_complete": False, "eligible_final_manifest_created": False,
        "final_test_access_allowed": False}
