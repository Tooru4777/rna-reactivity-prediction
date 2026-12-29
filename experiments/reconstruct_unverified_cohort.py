"""Metadata-only candidate reconstructions; never certify historical identity.

Contrasts sampling before quality filtering (candidate V5 recipe) with sampling
after quality filtering (candidate V7/V8 recipe). Missing original code/member
fingerprints cannot be replaced by matching counts from these reconstructions.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import pandas as pd

from experiments.recover_development_membership import open_source, source_fingerprint


def candidate_members(ordered_all, eligible_counts, requested=1000, seed=42):
    if type(requested) is not int or requested <= 0:
        raise ValueError("requested must be a positive integer")
    # Counter insertion order is the first *eligible* occurrence, which can
    # differ from the first raw occurrence when an earlier profile failed SN.
    eligible_order = [s for s, count in eligible_counts.items() if count > 0]
    private, summaries = {}, {}
    for recipe, universe in [("sample_before_quality", ordered_all), ("quality_before_sample", eligible_order)]:
        if len(universe) < requested:
            raise ValueError("Insufficient sequences for candidate recipe")
        sampled = random.Random(seed).sample(universe, requested)
        retained = sorted(s for s in sampled if eligible_counts[s] > 0)
        private[recipe] = {"sampled_sequences": sorted(sampled), "retained_sequences": retained}
        summaries[recipe] = {
            "sampled_unique_sequences": len(sampled),
            "retained_unique_sequences": len(retained),
            "eligible_profiles": sum(eligible_counts[s] for s in retained),
            "candidate_cohort_sha256": hashlib.sha256("\n".join(retained).encode()).hexdigest(),
            "original_membership_verified": False,
        }
    return private, summaries


def reconstruct(source, expected_sha256, requested=1000, seed=42, chunk_size=8192):
    fingerprint = source_fingerprint(source)
    if fingerprint["sha256"] != expected_sha256:
        raise ValueError("Candidate reconstruction source fingerprint mismatch")
    ordered_all = {}
    counts = Counter()
    rows = 0
    with open_source(source) as handle:
        for chunk in pd.read_csv(handle, usecols=["sequence", "SN_filter"], chunksize=chunk_size):
            rows += len(chunk)
            for sequence in chunk["sequence"].dropna().astype(str):
                ordered_all.setdefault(sequence, None)
            counts.update(chunk.loc[chunk["SN_filter"].eq(1), "sequence"].dropna().astype(str))
    private, summaries = candidate_members(list(ordered_all), counts, requested, seed)
    receipt = {"schema_version": 1, "source": fingerprint, "source_rows": rows, "sample_seed": seed, "requested_unique_sequences": requested, "candidates": summaries, "parsed_columns": ["sequence", "SN_filter"], "reactivity_columns_parsed": False, "original_source_snapshot_verified": False, "original_membership_verified": False, "history_complete": False, "final_test_access_allowed": False, "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "limit": "Source verification identifies this reconstruction input, not an unrecorded historical snapshot. Neither matching counts nor matching a different run's cohort hash proves executed source lineage or original members."}
    return private, receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.private_output.resolve() == args.receipt.resolve() or args.private_output.exists() or args.receipt.exists():
        parser.error("Use separate, new output paths")
    private, receipt = reconstruct(args.source, args.expected_source_sha256)
    payload = (json.dumps(private, indent=2, sort_keys=True) + "\n").encode()
    args.private_output.parent.mkdir(parents=True, exist_ok=True)
    args.private_output.write_bytes(payload)
    receipt["private_candidates_sha256"] = hashlib.sha256(payload).hexdigest()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
