"""Run the metadata/exclusion/ranking join on an internally generated fixture.

No user-source/cohort option exists. The small fixture is not the frozen final
cohort; the 1,000-RNA, assay and cluster floors and history gate remain pending.
"""

import argparse
import csv
import json
from pathlib import Path
import random
import shutil
import sys

import numpy as np
import pandas as pd

from src import cohort_selection_fixture as selection
from src import final_test_search_receipts as receipts
from src.final_test_metadata import scan_metadata
from experiments.check_synthetic_search_receipts import run_case


def generate_fixture():
    rng = random.Random(20261230)
    originals = ["".join(rng.choice("ACGU") for _ in range(120)) for _ in range(4)]
    development, *survivors = originals
    neighbors = []
    for position in [10, 90]:
        replacement = "ACGU"[("ACGU".index(development[position]) + 1) % 4]
        neighbors.append(development[:position] + replacement + development[position + 1:])
    s0, s1, s2 = survivors
    rows = [
        [development, "dev", "2A3_MaP", "1"],
        [neighbors[0], "near-f", "2A3_MaP", "1"],
        [s0, "same", "2A3_MaP", "1"],
        [s1, "s1", "DMS_MaP", "1"],
        [s0, "same", "2A3_MaP", "1"],
        [s0, "same", "DMS_MaP", "1"],
        [s0, "low-quality", "DMS_MaP", "0"],
        [s2, "s2", "2A3_MaP", "1"],
        [neighbors[1], "near-r", "DMS_MaP", "1"],
        [s1, "s1-repeat", "2A3_MaP", "1"],
        ["NNNN", "invalid-rna", "DMS_MaP", "1"],
        [s2, "invalid-assay", "unknown", "1"],
        ["A" * 207, "too-long", "DMS_MaP", "1"],
        ["", "empty-rna", "DMS_MaP", "1"],
    ]
    return rows, [development], survivors


def write_fixture(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sequence", "sequence_id", "experiment_type", "SN_filter", "reactivity_0001", "reactivity_error_0001"])
        writer.writerows(row + ["must-not-parse", "must-not-parse"] for row in rows)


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
    try:
        rows, development, survivors = generate_fixture()
        source = root / "fixture.csv"
        write_fixture(source, rows)
        raw = source.read_bytes()
        expected = {"sha256": receipts.sha256(raw), "size_bytes": len(raw)}
        (root / "fixture_source.json").write_bytes(receipts.json_bytes(expected))
        (root / "synthetic_development.json").write_bytes(receipts.json_bytes(development))
        profiles, scan = scan_metadata(source, expected_sha256=expected["sha256"], expected_size_bytes=expected["size_bytes"])
        run_case(root, binary, "exclusion", "exclusion", {"candidates": sorted({p.sequence for p in profiles}), "development": development}, 45)
        bundle_sha = receipts.sha256((root / "exclusion.receipt.json").read_bytes())
        result = selection.select_synthetic_profiles(source, expected_source=expected,
            development_sequences=development, exclusion_bundle=root / "exclusion.receipt.json",
            expected_bundle_sha256=bundle_sha, synthetic_take=3)
        expected_digests = {receipts.sha256(s.encode()) for s in survivors}
        if set(result["selected_sequence_digests"]) != expected_digests:
            raise ValueError("Synthetic positive/negative controls selected unexpected RNAs")
        ordinals = [p["row_ordinal"] for p in result["selected_profiles"]]
        if ordinals != [2, 3, 4, 5, 7, 9]:
            raise ValueError("Eligible duplicate profiles or original row ordinals were lost")
        if result["exclusion_counts"] != {"exact_unique": 1, "search_unique": 3, "overlap_unique": 1, "union_unique": 3}:
            raise ValueError("Exact and similarity exclusion controls did not match")
        result_path = root / "fixture.selection.json"
        result_path.write_bytes(receipts.json_bytes(result))
        summary = {"synthetic_engineering_check_passed": True,
            "protocol_id": receipts.PROTOCOL_ID, "synthetic_seed": 20261230,
            "source_rows": len(rows), "eligible_profiles": len(profiles),
            "eligible_unique_sequences": scan["eligible_unique_sequences"],
            "source": expected, "actual_searches": 2,
            "exclusion_counts": result["exclusion_counts"],
            "selected_unique_sequences": len(expected_digests),
            "selected_profiles": len(ordinals), "selected_row_ordinals": ordinals,
            "duplicate_same_id_same_assay_profiles_preserved": 2,
            "frozen_tool_pin_verified": result["frozen_tool_pin_verified"],
            "tool_version": receipts.FROZEN_TOOL[0], "tool_binary_sha256": receipts.FROZEN_TOOL[1],
            "search_bundle_sha256": bundle_sha, "selection_sha256": receipts.sha256(result_path.read_bytes()),
            "python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
            "implementation_sha256": {"runner": receipts.sha256(Path(__file__).read_bytes()),
                "selection": receipts.sha256(Path(selection.__file__).read_bytes()),
                "search_validator": receipts.sha256(Path(receipts.__file__).read_bytes())},
            "reactivity_columns_parsed": False, "history_complete": False,
            "formal_size_and_cluster_floors_checked": False,
            "eligible_final_manifest_created": False, "final_test_access_allowed": False}
        (root / "summary.json").write_bytes(receipts.json_bytes(summary))
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError) as exc:
        (root / "failure.json").write_bytes(receipts.json_bytes({"synthetic_engineering_check_passed": False, "error": str(exc), "final_test_access_allowed": False}))
        print("Synthetic selection failed; original artifacts and failure.json preserved", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
