# Recorded commands and artifact checks

These are the portable Python/Kaggle commands and exact source revisions used
in this workspace. Submission ran under isolated Kaggle CLI 2.2.5 in WSL;
local verification used Anaconda Python with pandas 2.2.2. Absolute personal
paths and credentials are omitted. Version 2 is now COMPLETE and its actual
outputs passed acceptance; no replacement or further retry is needed.

## Original bounded submissions

Version 1 used a checkout at `e97b1f1ff1606c1e5d82ed6299c0716d8996b3f4`:

```bash
python kaggle/submit_gpu.py --commit e97b1f1ff1606c1e5d82ed6299c0716d8996b3f4 --mode smoke --kernel-id tooru4777/rna-reactivity-readiness-smoke --timeout 1800
```

Version 2 used a checkout at `d72bff2adb3604203f9e1a7a365099810b78cd0b`:

```bash
python kaggle/submit_gpu.py --commit d72bff2adb3604203f9e1a7a365099810b78cd0b --mode smoke --kernel-id tooru4777/rna-reactivity-readiness-smoke --timeout 1800
```

The helper and runner must come from the listed checkout when reproducing an
attempt. The second command changed bounded discovery and startup logging;
it did not change the development cohort, models or test-access policy.

Observe and download that existing version without creating another run:

```bash
kaggle kernels status tooru4777/rna-reactivity-readiness-smoke
kaggle kernels output tooru4777/rna-reactivity-readiness-smoke/2 -p outputs/readiness-smoke-v2 --file-pattern '[.](json|csv|log)$' --quiet
```

The following command was executed against the completed version-2 outputs:

```bash
python experiments/validate_smoke_archive.py outputs/readiness-smoke-v2 --expected-commit d72bff2adb3604203f9e1a7a365099810b78cd0b --receipt outputs/readiness-smoke-v2-validation.json
```

The command returned success. Its original score-free receipt is preserved in
[the committed validation receipt](gpu_smoke_v2_validation_2026-12-28.json).
A rerun must use a new receipt path because existing receipts are not
overwritten. The check compares artifact/runtime-reported source identity
rather than rereading the full CSV.

Before execution, version 2's persisted source and metadata were retrieved with:

```bash
kaggle kernels pull tooru4777/rna-reactivity-readiness-smoke/2 -p outputs/readiness-smoke-v2-source -m
```

Both local helper/runner texts were first compared to Git blobs at
`d72bff2adb3604203f9e1a7a365099810b78cd0b`. `stage_submission` from that helper
then generated a private smoke payload with the same commit and kernel ID.
Its UTF-8 LF bytes, as emitted by the original Linux environment, exactly
matched the server-saved script. Metadata checks confirmed private status,
GPU enabled, `NvidiaTeslaT4`, the one competition source and no other input
sources. The [receipt](gpu_smoke_v2_submission_verification_2026-12-28.json)
retains both downloaded-file hashes. This is a source/configuration check,
not evidence of a completed GPU execution.

## Metadata-only historical membership reproduction

The official OLD file was downloaded alone; the mounted competition corpus was
not downloaded in full:

```bash
kaggle competitions download -c stanford-ribonanza-rna-folding -f OLD/train_data.csv -p ../tmp/rna-old-source --quiet
```

The download used here is `../tmp/rna-old-source/OLD/train_data.csv.zip`.
This PR's generic recovery utility was then executed with the following exact
arguments; both archived sequence-set fingerprints and 1,820 eligible profiles
matched. Its [receipt](old_membership_reproduction_2026-12-28.json) pins the
recovery script bytes, newly retrieved source bytes, and private output hash.

```bash
python experiments/recover_development_membership.py --source ../tmp/rna-old-source/OLD/train_data.csv.zip --archives results/kaggle-v9-bff599f results/kaggle-v10-fec86dc --private-output outputs/exposure-recovery/reproduced-v9-v10-membership.private.json --receipt docs/old_membership_reproduction_2026-12-28.json
```

Only `sequence` and `SN_filter` are parsed. The source bytes are streamed for
hashing; reactivity columns are not parsed. This recipe covers the archived
quality-eligible unique-sequence sampler, not the different V4/V5 recipes or
all historical development. Raw members stay under ignored `outputs/`.

## Local regression environment

```bash
MPLBACKEND=Agg MKL_THREADING_LAYER=SEQUENTIAL python -c "import torch,pytest; torch.set_num_threads(2); raise SystemExit(pytest.main(['-q']))"
```

On Windows, set these environment variables before the equivalent Python
command. The sequential MKL layer avoids duplicate OpenMP runtimes in the
local environment; no unsupported duplicate-runtime bypass was enabled.
