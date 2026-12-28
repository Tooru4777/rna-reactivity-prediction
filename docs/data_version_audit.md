# Data-version audit and rerun decision

Audit date: 2026-12-21 (Asia/Taipei).

This audit covers both `main`'s V9 archive and the V10/V17/V18 evidence already
present in PR #3, which was still a draft at the initial audit and was merged
as `30aca6be255e25cbd3f6b799d8d1d51b6a7e00c5` on 2026-12-21. Finding newer development runs changes the rerun
decision: an OLD-data result on `main` does not mean corrected-data training
has never been performed.

## Official correction and observed local source

The [Kaggle data description](https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding/data?select=train_data.csv)
states that `OLD/train_data.csv` was superseded on October 27, 2023 because
of corrections to `reactivity_error_*` and a few `SN_filter` values. It states
that other columns were unchanged. The models exclude error columns but use
`SN_filter` to select eligible profiles and sample sequences, so eligibility
changes can affect a training cohort.

A complete CSV was already available locally. This audit read its bytes and
rebuilt the selected cohort; it did not download a new copy or train models.
The measured source fingerprint is:

```text
bytes: 2364840039
SHA-256: 527fbcd94ea474054a08346df356ed29381cf2ecb41a84149d8f62c4865a1684
```

These values match the corrected-current snapshot recorded in both V17 and
V18. They establish identity with those archived source bytes, not agreement
with a Kaggle-published official checksum or proof that this is the latest
possible dataset revision. A directory name alone cannot establish version.

## Cohort reconstruction

Using the recorded 1,000-sequence sample size and seed 42, the current loader
reconstructed the following development cohort:

| Check | Recomputed value | V17/V18 archive |
|---|---:|---|
| Unique RNA sequences | 1,000 | Matches |
| Eligible profiles | 1,781 | Matches |
| 2A3 profiles | 845 | Matches |
| DMS profiles | 936 | Matches |
| Finite measured targets | 176,351 | Matches |

The sorted unique-sequence fingerprint matches
`489cab574a91962284be85374254663380ca056c03d6847c7429d31cca0f636a`.
The deterministic cohort-data fingerprint, including the archived modeling
columns, targets, missing values, profile multiplicity and source row order,
matches `b22fa846f25f22bb096045abb9ee5706028e1f60d78cf751c6329bfb7410a89b`.

The machine-readable [audit receipt](data_source_audit_2026-12-21.json) records
the comparisons for all four archives and the local parser versions. No RNA
sequences, source rows, private local paths or model outputs are included.

V9/V10 instead record 1,820 profiles, 178,937 targets and unique-sequence
fingerprint `94fdb9d6195604243b5fbb290b7c1d38ceb3fee810f959fc3e06514783ae366a`.
The sequence sets differ. **This is not evidence that exactly 39 bad profiles
were removed.** Sampling uses the first-occurrence order of eligible sequences;
changing their membership or order can change the seed-42 sample. The complete
OLD CSV is not available for this audit, so per-row flag changes and their
effects have not been counted. The small earlier 1,000-row CSV slice cannot
substitute for the full OLD source or the 1,000-sequence V9/V10 cohort.

Subsequent work on the same date retrieved the official OLD file and recovered
the complete V9/V10 sequence membership using metadata only. The original
source audit above did not perform that recovery or compare OLD target values;
its receipt is unchanged. See the [readiness review](final_test_readiness_2026-12-21.md)
for the later membership evidence and the remaining incomplete history.

## Which experiments need training again?

| Evidence | Decision for this change |
|---|---|
| V9/V10: four models, 15 epochs, OLD-data repeated holdouts | Preserve as historical evidence. No rerun is necessary merely to retain history. To claim the original four-model/15-epoch comparison on corrected data, train a new version and archive it separately; never relabel these scores. |
| V17: six models x three seeds x three splits, corrected-data CV | Source and cohort match. Its 54 development evaluations do not need retraining solely because V9/V10 used OLD data. |
| V18: four models x three seeds x three splits, up to 60 epochs with early stopping | Source and cohort match. Its 36 development evaluations do not need retraining for this data-version issue. This does not prove universal convergence or independent generalization. |
| Frozen independent final test | Still pending and locked. It requires complete development-exposure evidence, a qualifying new cohort and the declared access gate. The frozen protocol reuses the three selected V18 checkpoints; this is a future evaluation, not a request to retrain. |
| Small-model ViennaRNA or probe-by-base extensions | Optional separate exploratory studies. They do not replace the frozen model selection or unlock its final test. |

No training or final-test evaluation was started during this audit. Historical
CSV/JSON/PNG archives, frozen protocol decisions, checkpoint hashes, and model
source are unchanged. Current-source scores must not be compared with OLD-data
scores as a controlled estimate of the correction's effect: cohorts, training
budgets, controls and evaluation protocols also differ.

## Input selection repairs

- An explicitly requested file must exist. A typo no longer causes the loader
  to search its parent and silently substitute a different CSV.
- Directory discovery and the Kaggle entrypoint require one non-OLD candidate.
  Multiple candidates fail instead of choosing by sort order or directory name.
- Paths under `OLD` remain rejected by default. The existing low-level
  `allow_legacy=True` argument is only for explicit historical reconstruction;
  the standard training CLI and Kaggle runner do not opt in.
- Source and cohort hashes already recorded by the V17/V18 pipeline remain
  the identity evidence. An accepted path is not itself a version certificate.

The model's frozen file includes some overstrong explanatory docstrings.
Their [documentation clarification](../README.md#model-design) is in README;
the source bytes and frozen evidence hashes have been preserved.

## Reproduce the provenance check

From the repository root, with the corrected snapshot available locally:

```bash
python experiments/audit_data_source.py \
  --data /path/to/current/train_data.csv \
  --archives results/kaggle-v9-bff599f results/kaggle-v10-fec86dc \
             results/kaggle-v17-9d904ff results/kaggle-v18-df2d87b \
  --output outputs/data_source_audit.json
```

To require a byte-and-cohort match, use `--require-match` and list only V17/V18.
The combined historical/current comparison above intentionally reports
`different_cohort` for V9/V10; it is not a failed current-data training run.

This utility hashes the source, reuses reconstructed cohorts across matching
sample configurations, and compares the archived fingerprints. It does not
load checkpoint files, calculate prediction errors, verify every historical
training decision, or certify final-test independence. Arithmetic archive
validation and the older checkpoint replay evidence are separate checks.

For checksum-preserving checkouts, the repository now declares LF endings in
`.gitattributes`. Windows automatic CRLF conversion can otherwise change
archive bytes without changing their logical text. Existing CRLF checkouts
should be checked out afresh with the attributes before byte-level validation;
do not replace archived checksums to accommodate converted files. Set
`MPLBACKEND=Agg` for headless local plotting tests.

Verification for this change: 159 local CPU tests passed, all four archive
validators passed, and all frozen evidence hashes still match. On the local
Windows Anaconda environment, tests used `MPLBACKEND=Agg` and
`MKL_THREADING_LAYER=SEQUENTIAL` to avoid duplicate OpenMP runtimes, plus two
PyTorch CPU threads. These checks do not reproduce the original GPU training.
