"""Recover archived sampled membership using sequence/SN_filter metadata only.

Supports the recorded quality-eligible, first-occurrence ordered unique-sequence
sampler used by V9/V10 and V17/V18. It does not reconstruct other sampling
recipes, validate historical targets, or certify complete development history.
Raw members must be written to private, ignored outputs rather than Git.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import zipfile

import pandas as pd


@contextmanager
def open_source(path):
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            members = [n for n in archive.namelist() if n.endswith("train_data.csv")]
            if len(members) != 1:
                raise ValueError("ZIP must contain exactly one train_data.csv")
            with archive.open(members[0]) as handle:
                yield handle
    else:
        with path.open("rb") as handle:
            yield handle


def source_fingerprint(path):
    digest = hashlib.sha256()
    size = 0
    with open_source(path) as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {"sha256": digest.hexdigest(), "size_bytes": size}


def recover_membership(source_path, archive_paths, chunk_size=8192):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    references = {}
    for archive_path in archive_paths:
        root = Path(archive_path)
        if root.name in references:
            raise ValueError("Archive names must be unique")
        references[root.name] = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    if not references:
        raise ValueError("At least one reference archive is required")
    configurations = {(r["sample_seed"], r["filtered_unique_sequences"]) for r in references.values()}
    if len(configurations) != 1:
        raise ValueError("Reference archives must share sample seed and sequence count")
    seed, count = configurations.pop()
    source = source_fingerprint(source_path)
    for reference in references.values():
        expected_source = reference.get("source_file_sha256")
        if expected_source and source["sha256"] != expected_source:
            raise ValueError("Source fingerprint differs from the reference snapshot")
        expected_bytes = reference.get("source_file_size_bytes")
        if expected_bytes is not None and source["size_bytes"] != expected_bytes:
            raise ValueError("Source size differs from the reference snapshot")

    counts = Counter()
    total_rows = 0
    with open_source(source_path) as handle:
        for chunk in pd.read_csv(
            handle, usecols=["sequence", "SN_filter"], chunksize=chunk_size,
        ):
            total_rows += len(chunk)
            counts.update(chunk.loc[chunk["SN_filter"].eq(1), "sequence"].dropna().astype(str))
    if len(counts) < count:
        raise ValueError("Insufficient quality-eligible unique sequences")
    selected = sorted(random.Random(seed).sample(list(counts), count))
    cohort_sha256 = hashlib.sha256("\n".join(selected).encode("utf-8")).hexdigest()
    profiles = sum(counts[s] for s in selected)
    checks = {
        name: {
            "cohort_sha256": cohort_sha256 == reference["cohort_sha256"],
            "eligible_profiles": profiles == reference["filtered_rows"],
            "unique_sequences": len(selected) == reference["filtered_unique_sequences"],
        }
        for name, reference in references.items()
    }
    success = all(all(item.values()) for item in checks.values())
    receipt = {
        "schema_version": 1,
        "recovery_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sampler": "quality-eligible first-occurrence ordered unique sequences; random.Random(seed).sample",
        "sample_seed": seed,
        "parsed_columns": ["sequence", "SN_filter"],
        "reactivity_columns_parsed": False,
        "source": source,
        "source_rows": total_rows,
        "unique_sequences": len(selected),
        "eligible_profiles": profiles,
        "cohort_sha256": cohort_sha256,
        "checks": checks,
        "membership_recovered": success,
        "history_complete": False,
        "final_test_access_allowed": False,
        "limits": [
            "Source bytes identify this retrieval; absent historical source hashes are not retroactively verified.",
            "This recovers membership and eligibility counts, not historical target values, model execution, or complete exposure history.",
        ],
    }
    private = {"archives": sorted(references), "source": source, "sequences": selected}
    return private, receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--archives", required=True, nargs="+", type=Path)
    parser.add_argument("--private-output", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, default=8192)
    args = parser.parse_args(argv)
    if args.private_output.resolve() == args.receipt.resolve():
        parser.error("Private membership and public receipt must use separate paths")
    private, receipt = recover_membership(args.source, args.archives, args.chunk_size)
    if receipt["membership_recovered"]:
        payload = (json.dumps(private, indent=2, sort_keys=True) + "\n").encode("utf-8")
        args.private_output.parent.mkdir(parents=True, exist_ok=True)
        args.private_output.write_bytes(payload)
        receipt["private_membership_sha256"] = hashlib.sha256(payload).hexdigest()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["membership_recovered"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
