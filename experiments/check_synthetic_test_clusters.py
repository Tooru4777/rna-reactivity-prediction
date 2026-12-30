"""Exercise frozen-tool all-vs-all, connected components and singletons.

Internally generated controls plus a fresh metadata/selection fixture only.
No competition source, targets, model, formal cohort or GPU job is used.
"""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import random
import shutil
import sys

from src import final_test_search_receipts as receipts
from src import synthetic_test_clusters as clusters
from src.final_test_metadata import scan_metadata
from experiments import check_synthetic_cohort_selection as selection_runner
from experiments.check_synthetic_search_receipts import run_case


def connected_control():
    rng = random.Random(20261230)
    a, singleton = ["".join(rng.choice("ACGU") for _ in range(120)) for _ in range(2)]
    def mutate(sequence, positions):
        bases = list(sequence)
        for i in positions:
            bases[i] = "ACGU"[("ACGU".index(bases[i]) + 1) % 4]
        return "".join(bases)
    b_positions = [i for start in range(0, 117, 13) for i in [start, start + 1]]
    c_positions = [i for start in range(6, 117, 13) for i in [start, start + 1]]
    b = mutate(a, b_positions)
    c = mutate(b, c_positions)
    return [a, b, c, singleton]


def cluster_case(root, binary, label, sequences):
    run_case(root, binary, label, "clustering", {"test": sequences}, 45)
    path = root / (label + ".receipt.json")
    result = clusters.build_synthetic_clusters(sequences, clustering_bundle=path,
        expected_bundle_sha256=receipts.sha256(path.read_bytes()))
    (root / (label + ".clusters.json")).write_bytes(receipts.json_bytes(result))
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
        parser.error("Binary differs from the frozen pin")
    root.mkdir(parents=True)
    binary = root / "tool/mmseqs-avx2"
    binary.parent.mkdir()
    shutil.copy2(args.binary, binary)
    binary.chmod(0o755)
    try:
        selection_root = root / "selection"
        with (root / "selection.stdout").open("w", encoding="utf-8") as log, redirect_stdout(log):
            status = selection_runner.main(["--binary", str(binary), "--output", str(selection_root)])
        if status != 0:
            raise ValueError("Preceding synthetic selection failed")
        selected_path = selection_root / "fixture.selection.json"
        selected_raw = selected_path.read_bytes()
        selected = json.loads(selected_raw)
        summary = json.loads((selection_root / "summary.json").read_bytes())
        if receipts.sha256(selected_raw) != summary["selection_sha256"]:
            raise ValueError("Synthetic selection fingerprint mismatch")
        source = selection_root / "fixture.csv"
        profiles, _ = scan_metadata(source, expected_sha256=summary["source"]["sha256"], expected_size_bytes=summary["source"]["size_bytes"])
        lookup = {receipts.sha256(p.sequence.encode()): p.sequence for p in profiles}
        selected_sequences = [lookup[d] for d in selected["selected_sequence_digests"]]
        chained = cluster_case(root, binary, "selected", selected_sequences)
        if chained["member_count"] != 3 or chained["cluster_count"] != 3 or chained["singleton_count"] != 3:
            raise ValueError("Selected independent synthetic RNAs did not remain singletons")
        attached = [{**p, "cluster_id": chained["assignments"][p["sequence_sha256"]]} for p in selected["selected_profiles"]]
        if len(attached) != 6 or receipts.sha256(selected_path.read_bytes()) != summary["selection_sha256"]:
            raise ValueError("Cluster mapping changed selected members or profiles")
        (root / "selected.profile_clusters.json").write_bytes(receipts.json_bytes(attached))
        control_sequences = connected_control()
        control = cluster_case(root, binary, "connected-control", control_sequences)
        ids = [receipts.sha256(s.encode()) for s in control_sequences]
        assignments = control["assignments"]
        if not assignments[ids[0]] == assignments[ids[1]] == assignments[ids[2]] or assignments[ids[3]] == assignments[ids[0]]:
            raise ValueError("Connected/singleton positive controls did not match")
        if control["cluster_size_distribution"] != {"1": 1, "3": 1}:
            raise ValueError("Unexpected connected-control component sizes")
        public = {"synthetic_engineering_check_passed": True,
            "protocol_id": receipts.PROTOCOL_ID, "tool_version": receipts.FROZEN_TOOL[0], "tool_binary_sha256": receipts.FROZEN_TOOL[1],
            "actual_searches": 4, "selection_searches": 2, "all_vs_all_searches": 2,
            "selected_fixture": {"members": chained["member_count"], "clusters": chained["cluster_count"], "singletons": chained["singleton_count"], "profile_records_preserved": len(attached), "selection_sha256_unchanged": True, "raw_hits": chained["raw_hit_count"], "self_hits": chained["self_hit_count"], "nonself_edges": chained["undirected_nonself_edges"]},
            "connected_control": {"members": control["member_count"], "clusters": control["cluster_count"], "singletons": control["singleton_count"], "size_distribution": control["cluster_size_distribution"], "raw_hits": control["raw_hit_count"], "self_hits": control["self_hit_count"], "nonself_edges": control["undirected_nonself_edges"]},
            "bundle_sha256": {name: receipts.sha256((root / (name + ".receipt.json")).read_bytes()) for name in ["selected", "connected-control"]},
            "cluster_result_sha256": {name: receipts.sha256((root / (name + ".clusters.json")).read_bytes()) for name in ["selected", "connected-control"]},
            "profile_clusters_sha256": receipts.sha256((root / "selected.profile_clusters.json").read_bytes()),
            "selection_sha256": summary["selection_sha256"],
            "implementation_sha256": {"runner": receipts.sha256(Path(__file__).read_bytes()), "clusters": receipts.sha256(Path(clusters.__file__).read_bytes()), "search_validator": receipts.sha256(Path(receipts.__file__).read_bytes())},
            "history_complete": False, "formal_size_and_cluster_floors_checked": False,
            "eligible_final_manifest_created": False, "final_test_access_allowed": False}
        (root / "summary.json").write_bytes(receipts.json_bytes(public))
        print(json.dumps(public, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError) as exc:
        (root / "failure.json").write_bytes(receipts.json_bytes({"synthetic_engineering_check_passed": False, "error": str(exc), "final_test_access_allowed": False}))
        print("Synthetic cluster check failed; artifacts and failure.json preserved", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
