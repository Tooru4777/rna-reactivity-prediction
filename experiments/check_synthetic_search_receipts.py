"""Exercise receipt capture/validation with pinned MMseqs2 and synthetic RNAs.

No competition file, targets, predictions, final members or access gate are used.
All artifacts stay in a new directory under ignored outputs/. This is a bounded
engineering experiment, not evidence that a real final-test audit has passed.
"""

import argparse
from pathlib import Path
import random
import shutil
import subprocess
import sys

from src import final_test_search_receipts as receipts


def artifact(root, path):
    data = path.read_bytes()
    return {"path": path.relative_to(root).as_posix(), "sha256": receipts.sha256(data), "size_bytes": len(data)}


def capture(root, argv, prefix, timeout):
    try:
        result = subprocess.run(argv, capture_output=True, timeout=timeout, check=False)
        stdout, stderr = result.stdout, result.stderr
        state = {"status": "completed", "returncode": result.returncode, "timed_out": False}
    except subprocess.TimeoutExpired as exc:
        stdout, stderr = exc.stdout or b"", exc.stderr or b""
        state = {"status": "timeout", "returncode": None, "timed_out": True}
    for suffix, data in [("stdout", stdout), ("stderr", stderr)]:
        path = root / (prefix + "." + suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        state[suffix] = artifact(root, path)
    return {**state, "argv": argv}


def run_case(root, binary, label, stage, roles, timeout):
    fastas = {}
    for role, sequences in roles.items():
        members = {receipts.sha256(s.encode()): s for s in sequences}
        path = root / label / (role + ".fasta")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes("".join(f">{d}\n{members[d]}\n" for d in sorted(members)).encode())
        fastas[role] = artifact(root, path)
    version = capture(root, [str(binary), "version"], label + "/version", timeout)
    searches = []
    for query, target in receipts.required_directions(stage):
        if version["returncode"] != 0:
            break
        direction = query + "_to_" + target
        prefix = label + "/" + direction
        output = root / (prefix + ".tsv")
        temporary = root / (prefix + "_fresh_db")
        if temporary.exists():
            raise ValueError("Fresh database directory already exists")
        command = receipts.search_argv(str(binary), str(root / fastas[query]["path"]), str(root / fastas[target]["path"]), str(output), str(temporary), len(roles[target]))
        state = capture(root, command, prefix, timeout)
        searches.append({**state, "query_role": query, "target_role": target, "query_fasta_sha256": fastas[query]["sha256"], "target_fasta_sha256": fastas[target]["sha256"], "fresh_databases": True, "temporary_path": temporary.relative_to(root).as_posix(), "hits": artifact(root, output) if output.exists() else None, "hit_count": len(output.read_bytes().splitlines()) if output.exists() else None})
        if state["returncode"] != 0:
            break
    bundle = {"schema_version": 1, "protocol_id": receipts.PROTOCOL_ID, "stage": stage, "execution_root": root.as_posix(), "tool": {"binary": artifact(root, binary), "version": receipts.FROZEN_TOOL[0], "version_command": version}, "fastas": fastas, "searches": searches}
    path = root / (label + ".receipt.json")
    path.write_bytes(receipts.json_bytes(bundle))
    pins = {role: data["sha256"] for role, data in fastas.items()}
    result = receipts.validate_bundle(path, expected_bundle_sha256=receipts.sha256(path.read_bytes()), expected_fasta_hashes=pins)
    (root / (label + ".validation.json")).write_bytes(receipts.json_bytes(result))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.output.resolve()
    repository = Path(__file__).resolve().parents[1]
    if not root.is_relative_to(repository / "outputs") or root.exists():
        parser.error("Use a new directory under ignored outputs/")
    if receipts.sha256(args.binary.read_bytes()) != receipts.FROZEN_TOOL[1]:
        parser.error("Binary differs from the frozen protocol pin")
    root.mkdir(parents=True)
    binary = root / "tool/mmseqs-avx2"
    binary.parent.mkdir()
    shutil.copy2(args.binary, binary)
    binary.chmod(0o755)
    rng = random.Random(20261230)
    synthetic = ["".join(rng.choice("ACGU") for _ in range(120)) for _ in range(3)]
    try:
        exclusion = run_case(root, binary, "exclusion", "exclusion", {"candidates": [synthetic[0]], "development": [synthetic[0]]}, 45)
        if not exclusion["excluded_candidate_digests"] or any(d["hit_count"] == 0 for d in exclusion["directions"]):
            raise ValueError("Synthetic identical-RNA positive control did not produce both hits")
        boundary = run_case(root, binary, "boundary", "boundary", {"train": [synthetic[0]], "cv": [synthetic[1]], "test": [synthetic[2]], "development": synthetic[:2]}, 45)
        summary = {"synthetic_engineering_check_passed": True, "protocol_id": receipts.PROTOCOL_ID, "tool_version": receipts.FROZEN_TOOL[0], "tool_binary_sha256": receipts.FROZEN_TOOL[1], "synthetic_seed": 20261230, "synthetic_unique_sequences": 3, "sequence_length": 120, "actual_searches": len(exclusion["directions"]) + len(boundary["directions"]), "exclusion_hits_by_direction": [d["hit_count"] for d in exclusion["directions"]], "boundary_hits_by_direction": [d["hit_count"] for d in boundary["directions"]], "bundle_sha256": {name: receipts.sha256((root / (name + ".receipt.json")).read_bytes()) for name in ["exclusion", "boundary"]}, "implementation_sha256": {"runner": receipts.sha256(Path(__file__).read_bytes()), "validator": receipts.sha256(Path(receipts.__file__).read_bytes())}, "history_complete": False, "eligible_final_manifest_created": False, "final_test_access_allowed": False}
        (root / "summary.json").write_bytes(receipts.json_bytes(summary))
        print(receipts.json_bytes(summary).decode(), end="")
        return 0
    except (ValueError, OSError) as exc:
        (root / "failure.json").write_bytes(receipts.json_bytes({"synthetic_engineering_check_passed": False, "error": str(exc), "final_test_access_allowed": False}))
        print("Synthetic experiment failed; preserved artifacts and failure.json", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
