"""Revalidate fixed-protocol search evidence; never authorize final testing.

Hashes establish artifact consistency, not honest execution or complete history.
The caller supplies independently anchored FASTA hashes. This component neither
builds a final cohort nor implements the history/access gate or test clusters.
"""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re


PROTOCOL_ID = "rna-final-2026-11-08-v1"
FROZEN_TOOL = ("18-8cc5c+ds-1", "01d0d7ea577d111743cca75740ee7c0200aebeaa64161e12a37ca9f1a4bdc73f")
FORMAT = "query,target,fident,qcov,tcov,alnlen,qlen,tlen"
OPTIONS = ["--search-type", "3", "--strand", "1", "-k", "8", "--min-seq-id", "0.8", "-c", "0.8", "--cov-mode", "0", "--alignment-mode", "3", "--seq-id-mode", "0", "-s", "7.5", "--threads", "1", "--mask", "0", "--split-memory-limit", "4G", "--format-output", FORMAT]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def required_directions(stage):
    if stage == "exclusion":
        return [("candidates", "development"), ("development", "candidates")]
    if stage == "boundary":
        parts = ("train", "cv", "test")
        return [("test", "development"), ("development", "test")] + [(a, b) for a in parts for b in parts if a != b]
    if stage == "clustering":
        return [("test", "test")]
    raise ValueError("Unknown search stage")


def search_argv(binary, query, target, output, temporary, target_count):
    return [binary, "easy-search", query, target, output, temporary, *OPTIONS, "--max-seqs", str(max(300, target_count))]


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Missing or invalid SHA-256")
    return value


def _relative(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("Artifact path must be a portable relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in {"", ".", ".."} for p in value.split("/")):
        raise ValueError("Artifact path must stay within the bundle")
    return value


def _artifact(root, record):
    if not isinstance(record, dict):
        raise ValueError("Missing artifact record")
    name = _relative(record.get("path"))
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Missing artifact or path outside bundle")
    data = path.read_bytes()
    if type(record.get("size_bytes")) is not int or record["size_bytes"] != len(data):
        raise ValueError("Artifact size mismatch")
    if sha256(data) != _digest(record.get("sha256")):
        raise ValueError("Artifact SHA-256 mismatch")
    return data


def _fasta(data):
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("FASTA must be ASCII") from exc
    lines = text.splitlines()
    if not lines or len(lines) % 2:
        raise ValueError("FASTA must contain nonempty digest/sequence records")
    members = {}
    for header, sequence in zip(lines[::2], lines[1::2]):
        if not header.startswith(">") or not re.fullmatch(r"[ACGU]{1,206}", sequence):
            raise ValueError("Invalid canonical RNA FASTA")
        digest = _digest(header[1:])
        if digest in members or digest != sha256(sequence.encode()):
            raise ValueError("Duplicate or incorrect FASTA digest")
        members[digest] = sequence
    canonical = "".join(f">{key}\n{members[key]}\n" for key in sorted(members)).encode()
    if data != canonical:
        raise ValueError("FASTA must be sorted, unwrapped and LF terminated")
    return members


def _success(record):
    if not isinstance(record, dict) or record.get("status") != "completed" or record.get("timed_out") is not False:
        raise ValueError("Command incomplete or timed out")
    if type(record.get("returncode")) is not int or record["returncode"] != 0:
        raise ValueError("Command failed or exit status is missing")


def _logs(root, command):
    stdout = _artifact(root, command.get("stdout"))
    stderr = _artifact(root, command.get("stderr"))
    fatal = rb"out of memory|std::bad_alloc|segmentation fault|core dumped|(?:^|\n)Killed(?:\s|$)"
    if re.search(fatal, stdout + b"\n" + stderr, re.IGNORECASE):
        raise ValueError("Fatal resource/runtime message in command logs")
    return stdout, stderr


@dataclass(frozen=True)
class Hit:
    query: str
    target: str
    fident: float
    qcov: float
    tcov: float
    alnlen: int
    qlen: int
    tlen: int


def _hits(data, queries, targets):
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Hits TSV is not UTF-8") from exc
    result = []
    for line in text.splitlines():
        fields = line.split("\t")
        if len(fields) != 8:
            raise ValueError("Malformed hits TSV row")
        query, target = fields[:2]
        if query not in queries or target not in targets:
            raise ValueError("Unknown or wrong-direction FASTA ID in hits")
        try:
            fractions = [float(x) for x in fields[2:5]]
            if not all(math.isfinite(x) and 0.8 <= x <= 1 for x in fractions):
                raise ValueError("Returned hit has inconsistent filter metrics")
            if not all(re.fullmatch(r"[1-9][0-9]*", x) for x in fields[5:]):
                raise ValueError("Alignment lengths must be positive integers")
            alnlen, qlen, tlen = map(int, fields[5:])
        except ValueError as exc:
            raise ValueError("Invalid hit metrics; no row may be silently ignored") from exc
        if qlen != len(queries[query]) or tlen != len(targets[target]) or alnlen > qlen + tlen:
            raise ValueError("Hit lengths disagree with FASTA")
        result.append(Hit(query, target, *fractions, alnlen, qlen, tlen))
    return result


def validate_bundle(bundle_path, *, expected_bundle_sha256, expected_fasta_hashes, tool_pin=FROZEN_TOOL):
    """Validate exclusion, eight boundary directions, or test all-vs-all.

    A non-frozen tool_pin is useful only for synthetic unit fixtures and is
    explicitly identified in the result. No successful result authorizes access.
    Caller-anchored hashes must come from a separately reviewed metadata path.
    """
    path = Path(bundle_path)
    root = path.parent
    raw = path.read_bytes()
    if sha256(raw) != _digest(expected_bundle_sha256):
        raise ValueError("Bundle receipt SHA-256 mismatch")
    bundle = json.loads(raw)
    if not isinstance(bundle, dict):
        raise ValueError("Bundle must be a JSON object")
    if raw != json_bytes(bundle):
        raise ValueError("Bundle JSON must use canonical serialization")
    if type(bundle.get("schema_version")) is not int or bundle["schema_version"] != 1 or bundle.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("Unknown receipt schema or protocol")
    directions = required_directions(bundle.get("stage"))
    roles = {role for pair in directions for role in pair}
    fastas = bundle.get("fastas")
    if not isinstance(fastas, dict) or not isinstance(expected_fasta_hashes, dict) or set(fastas) != roles or set(expected_fasta_hashes) != roles:
        raise ValueError("Missing or unexpected FASTA roles")
    members = {}
    for role in sorted(roles):
        data = _artifact(root, fastas[role])
        if sha256(data) != _digest(expected_fasta_hashes[role]):
            raise ValueError("FASTA differs from caller-anchored metadata input")
        members[role] = _fasta(data)
    if bundle["stage"] == "boundary":
        development = set(members["development"])
        if not set(members["train"]) <= development or not set(members["cv"]) <= development:
            raise ValueError("Development set does not contain frozen train/CV")
        if set(members["train"]) & set(members["cv"]) or set(members["test"]) & development:
            raise ValueError("Exact sequence overlap at the boundary")
    execution_root = bundle.get("execution_root")
    if not isinstance(execution_root, str) or "\\" in execution_root or not (execution_root.startswith("/") or re.match(r"^[A-Za-z]:/", execution_root)) or execution_root.endswith("/") or any(p in {".", ".."} for p in execution_root.split("/")):
        raise ValueError("Missing canonical original execution root")
    def executed(record):
        return execution_root + "/" + _relative(record.get("path"))
    tool = bundle.get("tool", {})
    if not isinstance(tool, dict):
        raise ValueError("Missing tool record")
    binary_record = tool.get("binary")
    binary = _artifact(root, binary_record)
    if tool.get("version") != tool_pin[0] or sha256(binary) != tool_pin[1]:
        raise ValueError("Pinned tool version or binary mismatch")
    version = tool.get("version_command")
    _success(version)
    if version.get("argv") != [executed(binary_record), "version"]:
        raise ValueError("Version command does not match pinned executable")
    stdout, _ = _logs(root, version)
    if version["stdout"]["path"] == version["stderr"]["path"]:
        raise ValueError("Version command must preserve separate stdout/stderr artifacts")
    if stdout.decode("utf-8").strip() != tool_pin[0]:
        raise ValueError("Actual version output disagrees with tool pin")
    searches = bundle.get("searches")
    if not isinstance(searches, list) or len(searches) != len(directions):
        raise ValueError("Incomplete search directions")
    seen, temp_paths = set(), set()
    output_paths = {version[name]["path"] for name in ("stdout", "stderr")}
    results, ledger, within_test_hits = [], [], []
    for search in searches:
        if not isinstance(search, dict):
            raise ValueError("Invalid search record")
        pair = (search.get("query_role"), search.get("target_role"))
        if pair not in directions or pair in seen:
            raise ValueError("Missing, duplicate or unexpected search direction")
        seen.add(pair)
        query, target = pair
        _success(search)
        if search.get("query_fasta_sha256") != fastas[query]["sha256"] or search.get("target_fasta_sha256") != fastas[target]["sha256"]:
            raise ValueError("Direction is bound to the wrong FASTA")
        temporary = _relative(search.get("temporary_path"))
        if temporary in temp_paths or search.get("fresh_databases") is not True:
            raise ValueError("Each direction must use its own fresh database directory")
        temp_paths.add(temporary)
        if any(not isinstance(search.get(name), dict) for name in ("hits", "stdout", "stderr")):
            raise ValueError("Missing result/log artifact record")
        names = [_relative(search[name].get("path")) for name in ("hits", "stdout", "stderr")]
        if len(set(names)) != 3 or output_paths.intersection(names):
            raise ValueError("Each command must preserve separate result/log artifacts")
        output_paths.update(names)
        expected_argv = search_argv(executed(binary_record), executed(fastas[query]), executed(fastas[target]), executed(search.get("hits", {})), execution_root + "/" + temporary, len(members[target]))
        if search.get("argv") != expected_argv:
            raise ValueError("Command paths or fixed search parameters disagree")
        _logs(root, search)
        hits = _hits(_artifact(root, search.get("hits")), members[query], members[target])
        if type(search.get("hit_count")) is not int or search["hit_count"] != len(hits):
            raise ValueError("Reported hit count disagrees with raw TSV")
        if bundle["stage"] == "boundary" and hits:
            raise ValueError("Qualifying cross-boundary hit blocks evaluation")
        results.append({"query_role": query, "target_role": target, "hit_count": len(hits)})
        if bundle["stage"] == "clustering":
            within_test_hits.extend(vars(hit) for hit in hits)
            continue
        for hit in hits:
            ledger.append({"direction": query + "_to_" + target, "candidate": hit.query if query == "candidates" else hit.target, "development": hit.target if query == "candidates" else hit.query, "fident": hit.fident, "qcov": hit.qcov, "tcov": hit.tcov, "alnlen": hit.alnlen, "qlen": hit.qlen, "tlen": hit.tlen, "reason": "returned_fixed_filter_hit"})
    result = {"schema_version": 1, "stage": bundle["stage"], "receipt_sha256": sha256(raw), "receipt_consistency_verified": True, "frozen_tool_pin_verified": tool_pin == FROZEN_TOOL, "directions": sorted(results, key=lambda r: (r["query_role"], r["target_role"])), "excluded_candidate_digests": sorted({r["candidate"] for r in ledger}), "exclusion_ledger": ledger, "history_complete": False, "final_test_access_allowed": False, "limit": "Artifact consistency is not execution authenticity, complete-history approval, a cohort lock, or an access gate."}
    if bundle["stage"] == "clustering":
        result["within_test_hits"] = within_test_hits
    return result
