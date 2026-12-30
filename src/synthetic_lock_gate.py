"""Synthetic-only numeric floors and immutable dependency-lock rehearsal.

This is not a production access gate. No result from this module permits target
access, certifies real exposure history, or replaces model/runtime dependencies.
"""

from collections import defaultdict
import json
from pathlib import Path

from . import final_test_search_receipts as receipts
from . import cohort_selection_fixture as selection
from . import synthetic_test_clusters as clusters
from .final_test_metadata import scan_metadata, ASSAYS


FORMAL_RNAS = 1000
MIN_ASSAY_RNAS = 100
MIN_CLUSTERS = 100
PROTOCOL_SHA256 = "5c8e37ba4bc33093a6f425295a87896a811f46416f77a61e7a6463cf773fe8b9"
FREEZE_SHA256 = "847f53be8f1ca5bf2aebfd50753ee007339ece348b87bb0d7c60ce9e5104a0c3"
DEPENDENCIES = {
    "protocol": (), "freeze": ("protocol",),
    "source_csv": ("freeze",), "development": ("freeze",),
    "history": ("development",),
    "exclusion": ("source_csv", "development", "history", "freeze"),
    "selection": ("source_csv", "development", "history", "exclusion", "freeze"),
    "cluster_search": ("selection", "freeze"),
    "clusters": ("selection", "cluster_search"),
    "boundary": ("selection", "development", "history", "freeze"),
}


class GateRejected(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def reject(code):
    raise GateRejected(code)


def _digest(value):
    try:
        return receipts._digest(value)
    except ValueError:
        reject("INVALID_DIGEST")


def check_numeric_floors(selected_digests, profiles, assignments, *, source_sha256):
    """Recompute exact sample size and distinct-RNA assay/cluster floors."""
    _digest(source_sha256)
    if not isinstance(selected_digests, list) or len(selected_digests) != FORMAL_RNAS:
        reject("FLOOR_SAMPLE_SIZE")
    for digest in selected_digests:
        _digest(digest)
    members = set(selected_digests)
    if len(members) != FORMAL_RNAS:
        reject("DUPLICATE_MEMBER")
    if not isinstance(profiles, list) or not profiles:
        reject("MISSING_PROFILES")
    assay_members = {assay: set() for assay in ASSAYS}
    keys, covered = set(), set()
    for profile in profiles:
        if not isinstance(profile, dict): reject("INVALID_PROFILE")
        digest = profile.get("sequence_sha256")
        assay = profile.get("experiment_type")
        ordinal = profile.get("row_ordinal")
        if not isinstance(digest, str) or not isinstance(assay, str) or digest not in members or assay not in assay_members or type(ordinal) is not int or ordinal < 0:
            reject("INVALID_PROFILE")
        if profile.get("source_sha256") != source_sha256 or not isinstance(profile.get("sequence_id"), str) or not profile["sequence_id"].strip():
            reject("PROFILE_SOURCE_OR_ID")
        if ordinal in keys: reject("DUPLICATE_PROFILE_KEY")
        keys.add(ordinal); covered.add(digest); assay_members[assay].add(digest)
    if covered != members: reject("PROFILE_COVERAGE")
    if any(len(values) < MIN_ASSAY_RNAS for values in assay_members.values()):
        reject("FLOOR_ASSAY_UNIQUE_RNAS")
    if not isinstance(assignments, dict) or set(assignments) != members:
        reject("CLUSTER_MEMBER_COVERAGE")
    groups = defaultdict(list)
    for digest, cluster_id in assignments.items():
        groups[_digest(cluster_id)].append(digest)
    for cluster_id, values in groups.items():
        expected = receipts.sha256("".join(d+"\n" for d in sorted(values)).encode())
        if cluster_id != expected: reject("CLUSTER_ID_MISMATCH")
    if len(groups) < MIN_CLUSTERS: reject("FLOOR_CLUSTER_COUNT")
    return {"unique_rnas": len(members), "profiles": len(profiles),
        "unique_rnas_by_assay": {a: len(assay_members[a]) for a in sorted(assay_members)},
        "clusters": len(groups), "synthetic_numeric_floors_passed": True}


def _json(data):
    try:
        value = json.loads(data)
    except (ValueError, UnicodeDecodeError): reject("INVALID_JSON")
    if not isinstance(value, dict) or data != receipts.json_bytes(value):
        reject("NONCANONICAL_JSON")
    return value


def require_formal_test_access(_result):
    """A passing synthetic rehearsal is never a grant of real target access."""
    reject("SYNTHETIC_ONLY_NO_FORMAL_ACCESS")


def validate_synthetic_lock(lock_path, *, expected_lock_sha256,
                            tool_pin=receipts.FROZEN_TOOL, request_formal_access=False):
    if request_formal_access is not False:
        reject("SYNTHETIC_ONLY_NO_FORMAL_ACCESS")
    path = Path(lock_path)
    try:
        raw = path.read_bytes()
    except OSError:
        reject("LOCK_MISSING_OR_UNREADABLE")
    if receipts.sha256(raw) != _digest(expected_lock_sha256): reject("LOCK_HASH_MISMATCH")
    lock = _json(raw)
    if lock.get("schema_version") != 1 or type(lock.get("schema_version")) is not int or lock.get("purpose") != "synthetic_fixture_dependency_lock" or lock.get("scope") != "synthetic_fixture_only" or lock.get("protocol_id") != receipts.PROTOCOL_ID or lock.get("formal_access_authorized") is not False:
        reject("LOCK_SCOPE_OR_SCHEMA")
    artifacts, dependencies = lock.get("artifacts"), lock.get("dependencies")
    if not isinstance(artifacts, dict) or set(artifacts) != set(DEPENDENCIES) or not isinstance(dependencies, dict) or set(dependencies) != set(DEPENDENCIES):
        reject("MISSING_DEPENDENCY")
    data, paths = {}, set()
    for role, record in artifacts.items():
        try:
            data[role] = receipts._artifact(path.parent, record)
        except (ValueError, OSError): reject("ARTIFACT_MISSING_OR_CHANGED")
        if record["path"] in paths: reject("ALIASED_ARTIFACT_ROLES")
        paths.add(record["path"])
    for role, parents in DEPENDENCIES.items():
        links = dependencies[role]
        if not isinstance(links, dict) or set(links) != set(parents): reject("DEPENDENCY_KEYS")
        if any(links[parent] != artifacts[parent]["sha256"] for parent in parents):
            reject("DEPENDENCY_HASH_MISMATCH")
    if artifacts["protocol"]["sha256"] != PROTOCOL_SHA256 or artifacts["freeze"]["sha256"] != FREEZE_SHA256:
        reject("FROZEN_DECISIONS_CHANGED")
    development, history = _json(data["development"]), _json(data["history"])
    if development.get("scope") != "synthetic_fixture_only" or history.get("scope") != "synthetic_fixture_only":
        reject("HISTORY_SCOPE")
    if history.get("complete") is not True or history.get("reviewed") is not True or history.get("unresolved") != []:
        reject("HISTORY_UNRESOLVED")
    sequences = development.get("sequences")
    train, cv = development.get("train"), development.get("cv")
    try:
        dev_fasta = selection.fasta_bytes(sequences)
        train_fasta, cv_fasta = selection.fasta_bytes(train), selection.fasta_bytes(cv)
    except (ValueError, TypeError): reject("INVALID_DEVELOPMENT_ROSTER")
    if not isinstance(sequences, list) or len(set(sequences)) != len(sequences) or not isinstance(train, list) or not isinstance(cv, list) or len(set(train)) != len(train) or len(set(cv)) != len(cv) or not set(train) <= set(sequences) or not set(cv) <= set(sequences) or set(train) & set(cv):
        reject("INVALID_DEVELOPMENT_ROSTER")
    runs = history.get("runs")
    if not isinstance(runs, list) or not runs: reject("HISTORY_PROVENANCE")
    ids, exposed = set(), set()
    for run in runs:
        if not isinstance(run, dict) or not isinstance(run.get("run_id"), str) or not run["run_id"] or run["run_id"] in ids or run.get("input_artifact_sha256") != artifacts["development"]["sha256"]:
            reject("HISTORY_PROVENANCE")
        if not isinstance(run.get("sequence_digests"), list) or not run["sequence_digests"]:
            reject("HISTORY_PROVENANCE")
        for digest in run["sequence_digests"]: _digest(digest)
        if len(set(run["sequence_digests"])) != len(run["sequence_digests"]): reject("HISTORY_PROVENANCE")
        ids.add(run["run_id"]); exposed.update(run["sequence_digests"])
    if exposed != {receipts.sha256(s.encode()) for s in sequences}: reject("HISTORY_MEMBER_COVERAGE")
    if history.get("development_fasta_sha256") != receipts.sha256(dev_fasta): reject("HISTORY_PROVENANCE")
    def location(role): return path.parent / artifacts[role]["path"]
    source = {"sha256": artifacts["source_csv"]["sha256"], "size_bytes": artifacts["source_csv"]["size_bytes"]}
    try:
        selected = selection.select_synthetic_profiles(location("source_csv"), expected_source=source,
            development_sequences=sequences, exclusion_bundle=location("exclusion"),
            expected_bundle_sha256=artifacts["exclusion"]["sha256"], synthetic_take=FORMAL_RNAS, tool_pin=tool_pin)
    except (ValueError, OSError, KeyError): reject("SELECTION_REPLAY_FAILED")
    if receipts.json_bytes(selected) != data["selection"]: reject("SELECTION_CHANGED")
    profiles, _ = scan_metadata(location("source_csv"), expected_sha256=source["sha256"], expected_size_bytes=source["size_bytes"])
    lookup = {receipts.sha256(p.sequence.encode()): p.sequence for p in profiles}
    selected_sequences = [lookup[d] for d in selected["selected_sequence_digests"]]
    try:
        grouped = clusters.build_synthetic_clusters(selected_sequences, clustering_bundle=location("cluster_search"), expected_bundle_sha256=artifacts["cluster_search"]["sha256"], tool_pin=tool_pin)
    except (ValueError, OSError, KeyError): reject("CLUSTER_REPLAY_FAILED")
    if receipts.json_bytes(grouped) != data["clusters"]: reject("CLUSTERS_CHANGED")
    floors = check_numeric_floors(selected["selected_sequence_digests"], selected["selected_profiles"], grouped["assignments"], source_sha256=source["sha256"])
    try:
        boundary = receipts.validate_bundle(location("boundary"), expected_bundle_sha256=artifacts["boundary"]["sha256"], expected_fasta_hashes={"test": receipts.sha256(selection.fasta_bytes(selected_sequences)), "development": receipts.sha256(dev_fasta), "train": receipts.sha256(train_fasta), "cv": receipts.sha256(cv_fasta)}, tool_pin=tool_pin)
    except (ValueError, OSError, KeyError): reject("BOUNDARY_REPLAY_FAILED")
    if boundary["stage"] != "boundary": reject("BOUNDARY_REPLAY_FAILED")
    return {"schema_version": 1, "scope": "synthetic_fixture_only", "protocol_id": receipts.PROTOCOL_ID,
        "lock_sha256": receipts.sha256(raw), "synthetic_dependency_checks_passed": True,
        "synthetic_history_checks_passed": True, "numeric_floors": floors,
        "artifact_count": len(artifacts), "boundary_directions_verified": len(boundary["directions"]),
        "frozen_tool_pin_verified": grouped["frozen_tool_pin_verified"],
        "model_and_feature_dependencies_checked": False, "target_schema_checked": False,
        "history_complete": False, "eligible_final_manifest_created": False,
        "production_access_gate_implemented": False, "final_test_access_allowed": False}
