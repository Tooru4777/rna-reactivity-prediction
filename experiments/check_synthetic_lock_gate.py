"""Rehearse formal numeric floors and lock dependencies on generated data only."""

import argparse
import csv
import json
from pathlib import Path
import random
import shutil
import sys

from src import synthetic_lock_gate as gate
from src import final_test_search_receipts as receipts
from src import cohort_selection_fixture as selection
from src import synthetic_test_clusters as clusters
from src.final_test_metadata import scan_metadata
from experiments.check_synthetic_search_receipts import run_case


def generated_rows():
    rng = random.Random(20261230)
    sequences = ["".join(rng.choice("ACGU") for _ in range(120)) for _ in range(1002)]
    development, candidates = sequences[:2], sequences[2:]
    rows = [[s, f"dev-{i}", "2A3_MaP", "1"] for i, s in enumerate(development)]
    rows += [[s, f"rna-{i}", "2A3_MaP", "1"] for i, s in enumerate(candidates)]
    rows += [[s, f"rna-{i}", "DMS_MaP", "1"] for i, s in enumerate(candidates[:100])]
    rows += [[candidates[0], "rna-0", "2A3_MaP", "1"]]
    return rows, development


def write_source(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sequence", "sequence_id", "experiment_type", "SN_filter", "reactivity_0001"])
        writer.writerows(row + ["must-not-parse"] for row in rows)


def write_lock(root, role_paths, name="fixture.lock.json"):
    lock_path = root / name
    if lock_path.exists():
        raise ValueError("Existing fixture lock must not be overwritten")
    artifacts = {}
    for role, artifact_path in role_paths.items():
        raw = artifact_path.read_bytes()
        artifacts[role] = {"path": artifact_path.relative_to(root).as_posix(), "sha256": receipts.sha256(raw), "size_bytes": len(raw)}
    lock = {"schema_version": 1, "scope": "synthetic_fixture_only", "purpose": "synthetic_fixture_dependency_lock", "protocol_id": receipts.PROTOCOL_ID, "formal_access_authorized": False, "artifacts": artifacts,
        "dependencies": {role: {parent: artifacts[parent]["sha256"] for parent in parents} for role, parents in gate.DEPENDENCIES.items()}}
    lock_path.write_bytes(receipts.json_bytes(lock))
    return lock_path, receipts.sha256(lock_path.read_bytes())


def history_record(development, development_sha):
    return {"scope": "synthetic_fixture_only", "complete": True, "reviewed": True, "unresolved": [],
        "development_fasta_sha256": receipts.sha256(selection.fasta_bytes(development)),
        "runs": [{"run_id": "synthetic-dev", "input_artifact_sha256": development_sha, "sequence_digests": sorted(receipts.sha256(s.encode()) for s in development)}]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.output.resolve()
    repository = Path(__file__).resolve().parents[1]
    if not root.is_relative_to(repository / "outputs") or root.exists(): parser.error("Use a new directory under ignored outputs/")
    if receipts.sha256(args.binary.read_bytes()) != receipts.FROZEN_TOOL[1]: parser.error("Binary differs from frozen pin")
    root.mkdir(parents=True)
    binary = root / "tool/mmseqs-avx2"; binary.parent.mkdir()
    shutil.copy2(args.binary, binary); binary.chmod(0o755)
    try:
        rows, development = generated_rows()
        write_source(root/"source.csv", rows)
        source = (root/"source.csv").read_bytes()
        expected = {"sha256": receipts.sha256(source), "size_bytes": len(source)}
        roster = {"scope": "synthetic_fixture_only", "sequences": development, "train": development[:1], "cv": development[1:]}
        (root/"development.json").write_bytes(receipts.json_bytes(roster))
        (root/"history.json").write_bytes(receipts.json_bytes(history_record(development, receipts.sha256((root/"development.json").read_bytes()))))
        for name in ["final_test_protocol.md", "research_freeze_2026-11-08.json"]:
            shutil.copy2(repository/"docs"/name, root/name)
        profiles, _ = scan_metadata(root/"source.csv", expected_sha256=expected["sha256"], expected_size_bytes=expected["size_bytes"])
        run_case(root,binary,"exclusion","exclusion",{"candidates":sorted({p.sequence for p in profiles}),"development":development},60)
        selected = selection.select_synthetic_profiles(root/"source.csv", expected_source=expected, development_sequences=development, exclusion_bundle=root/"exclusion.receipt.json", expected_bundle_sha256=receipts.sha256((root/"exclusion.receipt.json").read_bytes()), synthetic_take=1000)
        (root/"selection.json").write_bytes(receipts.json_bytes(selected))
        lookup = {receipts.sha256(p.sequence.encode()):p.sequence for p in profiles}
        test_sequences = [lookup[d] for d in selected["selected_sequence_digests"]]
        run_case(root,binary,"cluster-search","clustering",{"test":test_sequences},60)
        grouped = clusters.build_synthetic_clusters(test_sequences,clustering_bundle=root/"cluster-search.receipt.json",expected_bundle_sha256=receipts.sha256((root/"cluster-search.receipt.json").read_bytes()))
        (root/"clusters.json").write_bytes(receipts.json_bytes(grouped))
        run_case(root,binary,"boundary","boundary",{"test":test_sequences,"development":development,"train":development[:1],"cv":development[1:]},60)
        paths = {"protocol":root/"final_test_protocol.md","freeze":root/"research_freeze_2026-11-08.json","source_csv":root/"source.csv","development":root/"development.json","history":root/"history.json","exclusion":root/"exclusion.receipt.json","selection":root/"selection.json","cluster_search":root/"cluster-search.receipt.json","clusters":root/"clusters.json","boundary":root/"boundary.receipt.json"}
        lock_path, lock_sha = write_lock(root,paths)
        result = gate.validate_synthetic_lock(lock_path, expected_lock_sha256=lock_sha)
        (root/"gate.validation.json").write_bytes(receipts.json_bytes(result))
        failures = {}
        try: gate.require_formal_test_access(result)
        except gate.GateRejected as exc: failures["formal_access_request"] = exc.code
        incomplete = history_record(development, receipts.sha256((root/"development.json").read_bytes()))
        incomplete["complete"] = False; incomplete["unresolved"] = ["synthetic-old-run"]
        (root/"incomplete-history.json").write_bytes(receipts.json_bytes(incomplete))
        failed_paths={**paths,"history":root/"incomplete-history.json"}
        failed_lock,failed_sha=write_lock(root,failed_paths,"incomplete-history.lock.json")
        try: gate.validate_synthetic_lock(failed_lock,expected_lock_sha256=failed_sha)
        except gate.GateRejected as exc: failures["incomplete_history"] = exc.code
        if failures != {"formal_access_request":"SYNTHETIC_ONLY_NO_FORMAL_ACCESS","incomplete_history":"HISTORY_UNRESOLVED"}: raise ValueError("Expected gate rejection did not occur")
        summary={"synthetic_engineering_check_passed":True,"actual_searches":11,"source_rows":len(rows),"numeric_floors":result["numeric_floors"],"artifact_count":result["artifact_count"],"boundary_directions_verified":result["boundary_directions_verified"],"lock_sha256":lock_sha,"gate_result_sha256":receipts.sha256((root/"gate.validation.json").read_bytes()),"observed_rejections":failures,"frozen_tool_pin_verified":result["frozen_tool_pin_verified"],"implementation_sha256":{"runner":receipts.sha256(Path(__file__).read_bytes()),"gate":receipts.sha256(Path(gate.__file__).read_bytes())},"history_complete":False,"eligible_final_manifest_created":False,"production_access_gate_implemented":False,"final_test_access_allowed":False}
        (root/"summary.json").write_bytes(receipts.json_bytes(summary))
        print(json.dumps(summary,indent=2,sort_keys=True))
        return 0
    except (ValueError,OSError,KeyError) as exc:
        (root/"failure.json").write_bytes(receipts.json_bytes({"synthetic_engineering_check_passed":False,"error":str(exc),"final_test_access_allowed":False}))
        print("Synthetic gate check failed; original evidence preserved",file=sys.stderr)
        return 1


if __name__=="__main__": raise SystemExit(main())
