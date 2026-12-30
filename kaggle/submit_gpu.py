"""Submit exact-commit smoke, development or convergence runs on Kaggle T4."""

import argparse
import json
from pathlib import Path
import re
import tempfile

ACCELERATOR = "NvidiaTeslaT4"
COMMIT_PLACEHOLDER = "__PIN_EXACT_COMMIT_BEFORE_SUBMISSION__"
SOURCE_DIRECTORY = Path(__file__).resolve().parent


def submission_settings(mode):
    """Keep plumbing smoke inside the already exposed V18 development cohort."""
    if mode == "smoke":
        return {
            "RNA_RUN_MODE": "smoke",
            "RNA_MAX_SEQUENCES": "1000",
            "RNA_EPOCHS": "1",
            "RNA_VALIDATION_SEEDS": "42",
            "RNA_SPLIT_METHOD": "all",
            "RNA_FROZEN_MANIFEST": "results/kaggle-v18-df2d87b/similarity_split_manifest.json",
            "RNA_EARLY_STOPPING_PATIENCE": "0",
            "RNA_EARLY_STOPPING_MIN_DELTA": "0",
            "RNA_VARIANTS": (
                "transformer_seq4 transformer_vienna_real7 "
                "transformer_vienna_shuffled7 transformer_vienna_zero7"
            ),
        }
    if mode not in ("development", "convergence"):
        raise ValueError(f"Unsupported submission mode: {mode}")
    settings = {
        "RNA_RUN_MODE": "development",
        "RNA_MAX_SEQUENCES": "1000",
        "RNA_EPOCHS": "20",
        "RNA_VALIDATION_SEEDS": "42 123 2026",
        "RNA_SPLIT_METHOD": "all",
        "RNA_VARIANTS": (
            "cnn_only cnn_bilstm transformer_seq4 transformer_vienna_real7 "
            "transformer_vienna_shuffled7 transformer_vienna_zero7"
        ),
    }
    if mode == "convergence":
        settings.update({
            "RNA_EPOCHS": "60",
            "RNA_EARLY_STOPPING_PATIENCE": "8",
            "RNA_EARLY_STOPPING_MIN_DELTA": "0.0001",
            "RNA_FROZEN_MANIFEST": "results/kaggle-v17-9d904ff/similarity_split_manifest.json",
            "RNA_VARIANTS": (
                "cnn_bilstm transformer_vienna_real7 "
                "transformer_vienna_zero7 transformer_vienna_shuffled7"
            ),
        })
    return settings


def stage_submission(directory, commit, mode="smoke", kernel_id=None,
                     source_directory=SOURCE_DIRECTORY):
    """Prepare inspectable files without importing the SDK or contacting Kaggle."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("--commit must be an exact lowercase 40-character SHA")
    if kernel_id is not None and not re.fullmatch(
        r"[A-Za-z0-9_-]+/[a-z0-9]+(?:-[a-z0-9]+)*", kernel_id
    ):
        raise ValueError("--kernel-id must be owner/lowercase-hyphenated-slug")

    source = Path(source_directory)
    metadata = json.loads((source / "kernel-metadata.json").read_text(encoding="utf-8"))
    runner = (source / metadata["code_file"]).read_text(encoding="utf-8")
    if runner.count(COMMIT_PLACEHOLDER) != 1:
        raise RuntimeError("Runner must contain exactly one commit placeholder")
    if kernel_id is not None:
        metadata["id"] = kernel_id
        metadata.pop("id_no", None)
        metadata["title"] = kernel_id.split("/", 1)[1].replace("-", " ").title()
    metadata["is_private"] = True
    metadata["enable_gpu"] = True
    metadata["machine_shape"] = ACCELERATOR

    settings = submission_settings(mode)
    settings["RNA_REPOSITORY_REF"] = commit
    prefix = "import os\n" + "\n".join(
        f"os.environ[{key!r}] = {value!r}" for key, value in settings.items()
    ) + "\n"
    staging = Path(directory)
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (staging / metadata["code_file"]).write_text(
        prefix + runner.replace(COMMIT_PLACEHOLDER, commit), encoding="utf-8"
    )
    return metadata


def create_api():
    """Import only for a real submission; offline staging needs no Kaggle SDK."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    return KaggleApi()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--mode", choices=("smoke", "development", "convergence"), default="smoke")
    parser.add_argument("--kernel-id", help="Private target kernel as owner/kernel-slug")
    parser.add_argument("--timeout", type=int, default=1800, help="Kaggle run timeout in seconds")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    with tempfile.TemporaryDirectory(prefix="rna-t4-submit-") as directory:
        try:
            metadata = stage_submission(directory, args.commit, args.mode, args.kernel_id)
        except ValueError as error:
            parser.error(str(error))
        api = create_api()
        api.authenticate()
        print(
            f"Submitting {args.commit} to {metadata['id']} "
            f"requesting {ACCELERATOR} (timeout {args.timeout}s)", flush=True,
        )
        response = api.kernels_push(
            str(directory), acc=ACCELERATOR, timeout=str(args.timeout),
        )
        if getattr(response, "error", None):
            raise RuntimeError(f"Kaggle rejected the submission: {response.error}")
        print(response)


if __name__ == "__main__":
    main()
