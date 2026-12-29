"""Recover archived digest-identified members from a metadata-only catalogue.

The catalogue supplies sequence strings, not the historical run's targets or
quality flags. Matching complete digest sets and raw-sequence cohort hashes
establishes member identity; it does not replay historical profile values.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from experiments.recover_development_membership import open_source, source_fingerprint


def validate_members(sequences, run, similarity):
    assignments = similarity.get("assignments", {})
    if not assignments or any(not re.fullmatch(r"[0-9a-f]{64}", key) for key in assignments):
        raise ValueError("Invalid or empty archived sequence digest set")
    if run["source_file_sha256"] != similarity["source_sha256"]:
        raise ValueError("Historical source fingerprints disagree")
    preprocessing = similarity["preprocessing"]
    for a, b in [("filtered_unique_sequences", "filtered_unique_sequences"), ("filtered_rows", "filtered_rows"), ("sample_seed", "sample_seed"), ("source_file_size_bytes", "source_size_bytes")]:
        if run[a] != preprocessing[b]:
            raise ValueError("Historical manifest metadata disagree")
    if len(assignments) != run["filtered_unique_sequences"]:
        raise ValueError("Archived member count mismatch")
    digest_hash = hashlib.sha256("\n".join(sorted(assignments)).encode()).hexdigest()
    if digest_hash != similarity["cohort_sha256"]:
        raise ValueError("Archived digest-set fingerprint mismatch")
    mapping = {}
    for sequence in sequences:
        digest = hashlib.sha256(sequence.encode()).hexdigest()
        if digest in assignments:
            if not re.fullmatch(r"[ACGU]{1,206}", sequence):
                raise ValueError("Noncanonical recovered RNA")
            if digest in mapping and mapping[digest] != sequence:
                raise ValueError("Sequence digest collision")
            mapping[digest] = sequence
    if set(mapping) != set(assignments):
        raise ValueError("Catalogue does not recover every archived member")
    members = sorted(mapping.values())
    cohort_hash = hashlib.sha256("\n".join(members).encode()).hexdigest()
    if cohort_hash != run["cohort_sha256"]:
        raise ValueError("Raw-sequence cohort fingerprint mismatch")
    return members


def recover(catalogue, run_path, similarity_path, chunk_size=8192):
    run = json.loads(Path(run_path).read_text(encoding="utf-8"))
    similarity = json.loads(Path(similarity_path).read_text(encoding="utf-8"))
    source = source_fingerprint(catalogue)
    def sequences():
        with open_source(catalogue) as handle:
            for chunk in pd.read_csv(handle, usecols=["sequence"], dtype=str, keep_default_na=False, chunksize=chunk_size):
                yield from chunk["sequence"]
    members = validate_members(sequences(), run, similarity)
    receipt = {
        "schema_version": 1,
        "catalogue_source": source,
        "historical_source_sha256": run["source_file_sha256"],
        "catalogue_role": "sequence-string lookup only, not historical quality flags or target values",
        "parsed_columns": ["sequence"],
        "reactivity_columns_parsed": False,
        "unique_sequences": len(members),
        "historical_reported_profiles": run["filtered_rows"],
        "historical_profile_values_replayed": False,
        "cohort_sha256": run["cohort_sha256"],
        "digest_set_sha256": similarity["cohort_sha256"],
        "membership_recovered": True,
        "history_complete": False,
        "final_test_access_allowed": False,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference_sha256": {"run_manifest": hashlib.sha256(Path(run_path).read_bytes()).hexdigest(), "similarity_manifest": hashlib.sha256(Path(similarity_path).read_bytes()).hexdigest()},
    }
    return {"sequences": members, "source": "archived digest set, mapped through metadata catalogue"}, receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, required=True)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--similarity-manifest", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.private_output.resolve() == args.receipt.resolve():
        parser.error("Private membership and public receipt must be separate")
    if args.private_output.exists() or args.receipt.exists():
        parser.error("Existing recovery outputs must not be overwritten")
    private, receipt = recover(args.catalogue, args.run_manifest, args.similarity_manifest)
    payload = (json.dumps(private, indent=2, sort_keys=True) + "\n").encode()
    args.private_output.parent.mkdir(parents=True, exist_ok=True)
    args.private_output.write_bytes(payload)
    receipt["private_membership_sha256"] = hashlib.sha256(payload).hexdigest()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
