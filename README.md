# RNA Reactivity Prediction with Audited Sequence Splits

A reproducible PyTorch ablation study for per-nucleotide RNA chemical
reactivity prediction using the
[Stanford Ribonanza RNA Folding](https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding)
dataset. The project compares CNN, Bi-LSTM, Transformer, and ViennaRNA-derived
secondary-structure features while auditing exact-sequence leakage in ordinary
row-random validation.

The experiments use real competition measurements only. Competition
data and model checkpoints are not redistributed.

## Data source and rerun status

The [official dataset description](https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding/data)
states that `OLD/train_data.csv` was replaced on October 27, 2023 after
corrections to `reactivity_error_*` and a few `SN_filter` values; other columns
were unchanged. The historical V9/V10 cohort used the superseded snapshot.
V17/V18 record a corrected-current source snapshot and a different selected
cohort. These versions must not be treated as interchangeable, because quality
eligibility is part of this project's cohort selection.

See the [data-version audit](docs/data_version_audit.md) for source checksums,
cohort checks, available evidence, and whether further training is needed.
Recomputing archived error totals checks saved arithmetic; replaying saved
checkpoints checks evaluation; neither is a new training run. The frozen V18
model choice and the locked final-test protocol remain in place.

The [final-test readiness review](docs/final_test_readiness_2026-12-21.md)
lists the remaining recovery, implementation, and access-gate requirements,
and separates the authorized development GPU simulation from formal testing.
The [short research summary](docs/research_summary.md) and
[completion record](docs/completion_goal_2027-01-11.md) provide a compact
reading path and the milestone's acceptance evidence.
That readiness milestone was delivered on 2026-12-28: the bounded 12-run GPU
smoke passed [artifact validation](docs/gpu_smoke_v2_validation_2026-12-28.json).
Independent final testing remains locked pending its documented prerequisites.

## Current V18 development evidence

The completed extended-budget development study is archived in
[`results/kaggle-v18-df2d87b`](results/kaggle-v18-df2d87b/README.md).
It uses the same current-data 1,000-sequence cohort and fixed similarity split
as V17: 1,781 eligible profiles, 176,351 measured positions, three training seeds,
four models and three split strategies. All 36 CV evaluations were replayed
from the downloaded checkpoints on CPU against the independently downloaded
source CSV; the maximum difference from GPU CV MAE was 1.45e-8.

| Model / baseline | Clustered CV MAE, mean ± sample SD |
|---|---:|
| Bi-LSTM | 0.220151 ± 0.001382 |
| Real ViennaRNA | 0.204259 ± 0.000647 |
| Zero structure channels | 0.228237 ± 0.002627 |
| Position-shuffled structure | 0.230184 ± 0.000237 |
| Train-only assay mean | 0.293335 |
| Train-only assay median | 0.279594 |

These are exploratory model-selection CV results. The three clustered runs
share one CV membership; SD reflects optimization variability, not three
independent cohorts. Twenty-five runs triggered early stopping; eleven reached
the 60-epoch budget without triggering it. This does not establish convergence
for every model. The original archived training plot averages surviving seeds
at late epochs and must not be interpreted as a fixed-three-seed trajectory;
see the reviewed replacement in the comprehensive review.

**Research design and model selection were frozen on 2026-11-08; final
evaluation remains locked pending the new cohort and exposure gate.** All
V17/V18 sequences have development exposure. An audited similarity manifest
alone does not make its test partition independent. The full development
history and qualifying neighbours must be excluded before test access.

The [comprehensive review](docs/comprehensive_review_2026-10-22.md) explains the
pipeline, verified repairs, reproducibility evidence and limits of the findings.

## Frozen research decision and rationale — 2026-11-08

**Decision: select `transformer_vienna_real7` and reuse the three existing V18
clustered checkpoints (seeds 42, 123, 2026; best epochs 33, 35, 48).** No refit,
seed cherry-picking, or prediction ensemble is part of this protocol.

The confirmatory question is whether this frozen predictor outperforms the
frozen train-only per-assay **median** baseline on new RNA sequences excluded
from all development exposure and qualifying similarity neighbours. The
primary model score is the arithmetic mean of the three seed-specific
nucleotide-weighted clipped test MAEs, not MAE of averaged predictions.

Rationale:

- **Use clustered CV for selection:** the fixed similarity-audited split is
  the declared development criterion. Random/grouped scores remain diagnostic
  and are not averaged into the selection objective.
- **Choose real ViennaRNA:** its mean clustered CV MAE is 0.204259, compared
  with Bi-LSTM 0.220151, zero channels 0.228237 and shuffled channels 0.230184.
  The same-width structure controls and checkpoint replay strengthen the
  development evidence, but do not establish a confirmatory structural effect.
- **Use assay median as the primary reference:** it is the constant reference
  aligned with L1 loss, fitted only on the original V18 clustered train rows.
  Assay mean remains a secondary sanity reference. Neither baseline is refit
  using the new cohort.
- **Reuse the verified checkpoints:** this freezes actual model bytes and
  avoids adding training or epoch-selection choices before confirmation.
  Real-vs-zero/shuffled comparisons stay exploratory; they are not additional
  confirmatory tests on the new cohort.

The new cohort design is fixed at 1,000 unique quality-eligible sequences from
the SHA-pinned corrected-current snapshot, with all eligible profiles retained.
Selection uses deterministic sequence-hash ranking after excluding the complete
development exposure registry (including V9/V10 and earlier runs, not merely
V17/V18) and neighbours found in both search directions. Minimum feasibility
requirements are 100 test similarity clusters and 100 unique RNAs per assay;
these are operational floors, not a statistical-power claim. Failure stops the
protocol instead of changing thresholds, sampling seeds or replacing members.

The primary contrast is median-baseline MAE minus model MAE. A paired,
10,000-replicate test-cluster bootstrap uses the same draws for all fixed seeds
and the baseline; a two-sided 95% interval strictly above zero is the sole
confirmatory superiority criterion. Macro-sequence and assay-specific MAE,
individual seed scores and sample SD are secondary. Training seeds are not
independent biological observations.

See the [frozen protocol](docs/final_test_protocol.md),
[machine-readable decisions and actual checkpoint hashes](docs/research_freeze_2026-11-08.json),
and [protocol checksums](docs/research_freeze_2026-11-08.sha256).
They specify source/version/hash lineage, metadata-only selection, nucleotide
search parameters, both development-exclusion directions, six train/CV/new-test
audit directions, bootstrap cluster construction, and fail-closed conditions.
The complete exposure registry, cohort membership and audit hashes are still
pending: **design frozen does not mean cohort instantiated or test unlocked**.

## Archived V10 benchmark

Current-data CV development evidence is archived in
[`results/kaggle-v17-9d904ff`](results/kaggle-v17-9d904ff/README.md).
It includes all 54 model/seed/split results, prediction health diagnostics,
similarity repairs and a checksum inventory. Its clustered CV mean MAE of
0.2086 for real ViennaRNA is exploratory development evidence, not a final-test
headline. V10 below is historical and uses the superseded data snapshot.

> **Historical, not the final headline result.** V10 used Kaggle's real
> `OLD/train_data.csv` snapshot. Kaggle now provides a corrected current
> `train_data.csv` with changed error fields and a small number of changed
> `SN_filter` values. The models did not consume error fields, but they did use
> `SN_filter`; therefore V10 remains an auditable benchmark and is not presented
> as the final current-data estimate. New runs fail closed if only `OLD` is
> available.

Kaggle Version 10 trained four controlled model variants on a quality-filtered
cohort of 1,000 unique RNA sequences (1,820 experimental profiles). Three
70/15/15 repeated holdouts used seeds 42, 123, and 2026. Model selection used
mean sequence-grouped CV MAE; each selected checkpoint was then evaluated on
that seed's held-out test partition.

All V10 variants used the same fixed 15-epoch budget. The best CV checkpoint
was selected within that budget. This historical ranking is conditional on
the shared configuration and does not establish which architecture would be
best after separate tuning or training to convergence. V18's longer-budget
development results above are separate evidence, with their own stopping limits.

| Model | Parameters | Grouped CV MAE | Held-out test MAE |
|---|---:|---:|---:|
| CNN only | 43,074 | 0.2249 ± 0.0052 | 0.2221 ± 0.0037 |
| CNN + Bi-LSTM | 702,786 | 0.2175 ± 0.0059 | 0.2137 ± 0.0042 |
| CNN + LSTM + Transformer | 2,282,306 | 0.2268 ± 0.0048 | 0.2228 ± 0.0040 |
| Full model (+ ViennaRNA 7d) | 2,283,266 | **0.1947 ± 0.0055** | **0.1919 ± 0.0026** |

Values are mean ± sample standard deviation over three seeds. The full model
was selected from grouped CV only. Its test value is an internal repeated-
holdout estimate, not a Kaggle leaderboard score or external validation result.

The same Transformer architecture improved from 0.2268 to 0.1947 grouped CV
MAE when three ViennaRNA MFE structure channels were added: an observed absolute
improvement of 0.0320 (14.1% relative). On held-out partitions, the corresponding
mean difference was 0.0310. The ViennaRNA model was also the best model in this
run; this supersedes the model ranking from the earlier single-split exploratory
experiment.

The complete compact evidence package is in
[`results/kaggle-v10-fec86dc`](results/kaggle-v10-fec86dc/README.md). It records the
training commit, cohort fingerprint, environment, split audits, per-seed scores,
aggregates, exact-length counts, and error analysis. The archived headline
metrics were independently recomputed from saved error numerators and
denominators to within `7.5e-9`; a SHA-256 inventory protects every compact
CSV, JSON, and PNG artifact.
This arithmetic check does not retrain a model or turn the historical OLD-data
scores into corrected-current estimates.

## Research question

The exploratory development study asked two scoped questions (the separate
confirmatory question is frozen above):

1. How do local, recurrent, attention-based, and predicted-structure features
   compare under the same training and evaluation protocol?
2. How much does row-random validation differ from validation that keeps every
   occurrence of an exact RNA sequence in one partition?

The study measures associations within this cohort. It does not claim
state-of-the-art performance, causal biological mechanisms, or generalisation
to unrelated RNA families.

## Data and cohort

The Kaggle runner requires the corrected current competition
`train_data.csv` and explicitly rejects any path whose components contain
`OLD`. It then:

1. requires `SN_filter == 1` quality eligibility;
2. samples unique sequences with a recorded sampling seed (or uses the full
   quality-filtered cohort when `--max-sequences 0` is requested);
3. retains every eligible experimental profile for those sequences; and
4. validates sequence, experiment, and reactivity fields before training.

The archived V10 cohort contains:

- 1,820 profiles across 1,000 exact sequences;
- 864 `2A3_MaP` and 956 `DMS_MaP` profiles;
- 691 sequences with both experiment types and 309 with one;
- 178,937 measured nucleotide targets; and
- sequence lengths from 115 to 206 nt (median 177 nt).

New Kaggle runs save the complete exact-length cohort table as
`sequence_length_distribution.csv` and a 1-nt unique-sequence histogram as
`sequence_length_histogram.png`. Counts are computed after deduplicating
experiment-profile rows by exact sequence, and zero-count lengths between the
minimum and maximum remain explicit in the CSV.

The V10 cohort has no exact duplicate rows. Its quality report records 129
repeated sequence/experiment keys rather than silently removing them because
the source can contain distinct experimental profiles for one key. Grouping by
sequence keeps all such profiles in the same partition.

## Audited sequence-split evaluation

The development protocols compare the following split strategies under their
recorded cohort, model configurations, and metric. V10 used the first two;
V17/V18 also include similarity-clustered development evaluation:

- **Row-random:** rows are split directly; repeated sequences can cross
  partitions.
- **Exact-sequence-grouped:** unique sequence identities are assigned 70/15/15 to
  train, CV, and test, then all associated profiles follow that assignment.
- **Similarity-clustered:** MMseqs2 operationally groups sequences at
  `--min-seq-id 0.8 -c 0.8 --cov-mode 0`. With `--seq-id-mode 0`, identity is
  identical aligned residues divided by alignment length; coverage mode 0 is
  alignment length divided by the longer sequence length. Whole clusters are
  allocated 70/15/15 using measured-target counts.

The MMseqs2 preprocessing records its version and parameters, uses a sorted
SHA-256-labelled FASTA, one thread, single-step connected-component clustering,
and a frozen assignment checksum. Because single-step clustering is heuristic
and can miss qualifying edges, manifest construction also runs six fresh,
directed `easy-search` checks between train, CV, and test at sensitivity 7.5.
Any cross-partition hit satisfying the same identity and coverage thresholds
merges the corresponding complete components, followed by deterministic
reallocation and a fresh audit of all six directions. The cohort, thresholds,
allocation seed and tolerance stay fixed. Repairs are logged in the manifest;
search failures, infeasible allocation or failure to converge remain fatal.
`final-eval` refuses a manifest without a complete,
checksum-matched audit. This supports the limited claim that no qualifying
cross-partition hit was detected under the recorded MMseqs2 procedure; it does
not establish that the partitions are universally homology-free.

The historical V10 row-random splits contained 153–158 overlapping sequences
between train and CV and 151–161 between train and test. Every grouped
train/CV/test overlap count was zero. Grouping raised mean CV MAE by 0.0044 for
CNN only, 0.0072 for CNN + Bi-LSTM, 0.0061 for the Transformer, and 0.0004 for
the ViennaRNA model.

These differences show that the row-random protocol is contaminated by exact-
sequence reuse. Their magnitude is model- and split-dependent: it combines
leakage removal with ordinary partition-composition variation and should not be
reported as a universal causal leakage effect.

## Model design

```text
ACGU one-hot ──> padding-safe CNN ──> packed Bi-LSTM ──> masked Transformer ──> reactivity
     + optional ViennaRNA MFE channels: paired-left, paired-right, unpaired
```

**Frozen-source documentation clarification.** The versioned model source is
unchanged because its hash is part of the frozen evidence. Some explanatory
docstrings are too strong: two stride-1 kernel-5 convolutions have a 9-nt local
sequence receptive field; Bi-LSTM context and attention capacity do not prove
learned base pairing or a sequence-length advantage; a residual connection does
not guarantee better training or scores. ViennaRNA channels are predicted
paired/unpaired states, not established base pairs, and may carry information
computed from the full sequence even in a CNN-only model.

The current ablation registry includes six variants:

1. CNN only;
2. CNN + Bi-LSTM;
3. CNN + Bi-LSTM + Transformer; and
4. the same full sequence architecture with three real ViennaRNA structure
   channels;
5. the identical 7D architecture with ViennaRNA positions deterministically
   shuffled within each RNA; and
6. the identical 7D architecture with all three structure channels zeroed.

The real, shuffled, and zero controls have identical parameter counts and, for
the same training seed, identical initialisation. The shuffle seed is fixed
independently of the training seed. These controls hold input width and parameter
count constant when testing the predictive value of correctly positioned
structure channels. They do not identify a biological mechanism or prove that
the predicted base pairs are correct.

Padding is excluded at each stage: per-position LayerNorm avoids batch-statistic
contamination, CNN padded activations are zeroed, the Bi-LSTM uses packed
sequences, and the Transformer receives an explicit padding mask. Tests check
padding invariance in both evaluation and training mode.

Training minimises masked L1 loss against targets clipped to `[0, 1]` while
leaving predictions unclipped so out-of-range predictions retain gradients.
Evaluation clips both predictions and targets and reports nucleotide-weighted
MAE over measured, non-padding positions.

## Held-out evaluation and error analysis

Every checkpoint is re-evaluated on CV after epoch selection. Run modes enforce
test discipline:

- `smoke`: exercises training, CV, controls, and artifact plumbing for all
  requested variants and writes `reportable=false`; it does not evaluate test
  targets or checkpoints;
- `development`: trains and evaluates CV only and does not evaluate test
  targets or checkpoints; and
- `final-eval`: currently fails before data access until the frozen independent-test
  design has a complete cohort, exposure audit and validated access gate. The retained downstream
  implementation is dormant and is not permission to evaluate test targets.

> **Version 13 protocol correction.** Version 13 contained a smoke branch that
> would have evaluated test. An earlier review recorded a P100 preflight
> failure after allocation of two T4 GPUs, before repository checkout or
> training. The V13 log was subsequently retrieved on 2026-12-29 together
> with its saved entrypoint; both confirm that preflight failure before checkout.
> The [history follow-up](docs/history_followup_2026-12-29.json) records their
> fingerprints. This conclusion covers that logged attempt only.
> The faulty branch has been removed. Formal
> evaluation still requires a frozen test excluded from model development.
> Smoke and development may load
> partition membership solely for split-integrity reporting, but they must not
> evaluate test targets, checkpoints, or model comparisons.

Outputs include nucleotide-weighted MAE and macro-sequence MAE. The latter first
pools all profiles for each exact RNA, then gives every sequence equal weight.
Controlled ViennaRNA comparisons use a paired 10,000-replicate bootstrap that
resamples whole similarity clusters. Positive improvement is defined as
reference MAE minus candidate MAE.

The archive contains error summaries by:

- sequence length;
- chemical-probing experiment (`2A3_MaP` versus `DMS_MaP`); and
- ViennaRNA paired versus unpaired position.

Schema v3 runs also fit one constant reactivity value per experiment type using
training targets only, then score that trivial baseline on CV (historical final runs also used test). It is a
sanity reference and is never included in neural-model selection.

The short 101–150 nt stratum contains few unique sequences in each grouped test
split, so the length figure is descriptive and is not used for a strong subgroup
claim.

## Reproducibility

### Convergence and final-test planning

The convergence submission uses the exact V17 similarity manifest and the same
1,000-sequence cohort and training seeds. It retrains Bi-LSTM and the real,
zero and shuffled ViennaRNA models from initialization for up to 60 epochs,
with CV early stopping (patience 8, material improvement 0.0001).
The absolute best CV checkpoint is retained even if a small improvement does
not reset patience. Per-assay train-only median baselines supplement the mean
reference; both use the same measured CV positions.

Submit with `python kaggle/submit_gpu.py --commit <pushed-SHA> --mode convergence`.
The actual epoch count and stopping flag are recorded per model. Research
design and model selection are now [frozen](docs/final_test_protocol.md); no
additional convergence run is required by that decision. Cohort construction
and test access remain locked. The entire development cohort is exposed by
the random/grouped runs and cannot supply an independent final test.

### Prediction health and development

Development evaluates untrained and CV-selected checkpoints on the same CV
memberships. `prediction_health_initial.csv` and `prediction_health.csv` record
raw prediction moments, fractions outside [0, 1], raw/clipped MAE, the all-zero
reference, and improvement over the train-only experiment-mean baseline.
Saturation (at least 95% clipped) and near-constant predictions are diagnostic
warnings, not evidence of biological usefulness. Baseline improvement must be
assessed by split and seed before reporting model performance.

`python kaggle/submit_gpu.py --commit <pushed-40-character-SHA> --mode development`
submits 1,000 current quality-filtered sequences, 20 epochs, seeds 42/123/2026,
all three splits and all six variants on T4 x2. Test targets are not evaluated.
This is exploratory CV evidence; model selection and final test remain separate.

### Local CPU checks

```bash
python -m pip install -r requirements.txt
python -m compileall -q src experiments kaggle tests
python -m pytest -q
python experiments/validate_archive.py results/kaggle-v10-fec86dc
python experiments/validate_development_archive.py results/kaggle-v17-9d904ff
python experiments/validate_development_archive.py results/kaggle-v18-df2d87b
```

### Kaggle GPU run

1. Accept the Ribonanza competition rules and attach the competition source.
2. Select Kaggle T4 x2 and enable Internet for dependency, MMseqs2, and repository
   access.
3. Configure `~/.kaggle/kaggle.json`.
4. Push the source commit, then run
   `python kaggle/submit_gpu.py --commit <pushed-40-character-SHA> --mode smoke`.
   The helper pins the runner in a temporary staging directory and leaves the
   repository placeholder unchanged.

The default submission mode is a non-reportable smoke test: the existing
1,000-sequence V18 development cohort and frozen manifest, one epoch, seed 42,
all three split strategies, and four
Transformer controls (sequence-only, real ViennaRNA, shuffled ViennaRNA, and
zero structure channels). Use `--kernel-id owner/private-smoke-slug` to keep
smoke outputs separate and `--timeout 1800` to bound the run. The runner probes
only known competition mounts; other layouts require `RNA_DATA_PATH` rather
than a recursive scan of the competition tree. V17 and V18 have already
completed development runs; inspect their evidence before scheduling another
GPU run.

The archived run used Python 3.12.13, PyTorch 2.7.1 + CUDA 11.8, ViennaRNA
features, and one Tesla P100 16 GB. New runs pin ViennaRNA 2.7.2, record exact
dependency versions, hash both the full source CSV and the selected cohort
including measured targets, and emit a train-only experiment-mean baseline.
The runner fails if measured competition data or ViennaRNA is unavailable; it
has no generated-data fallback.

## Repository layout

```text
src/                         models, data pipelines, MMseqs splitting, statistics
experiments/build_similarity_manifest.py  frozen MMseqs2 split preprocessing
experiments/run_ablation.py  repeated ablation and held-out evaluation
experiments/validate_archive.py independent compact-result validator
kaggle/                      private Kaggle GPU entrypoint and metadata
results/kaggle-v18-df2d87b/  current exploratory convergence artifacts
results/kaggle-v10-fec86dc/  historical OLD-data benchmark
tests/                       data, model, padding, training, and archive tests
docs/                        development journal
```

## Limitations

- V10 and V17/V18 each use a selected 1,000-sequence development cohort rather
  than the full Ribonanza corpus. V17/V18 training is complete for that selected
  cohort; full-corpus training and an independent final test have not been
  performed.
- Three repeated holdouts quantify seed sensitivity but do not replace an
  external test set or RNA-family-aware benchmark.
- MMseqs2 similarity clustering is an operational threshold definition, not a
  guarantee that every biologically related RNA family is separated.
- Archived V10 seeds used different held-out partitions. The pending final-test
  protocol specifies one frozen new cohort across all three fixed checkpoints;
  that formal evaluation has not been executed.
- Source targets outside `[0, 1]` are retained and clipped for the competition
  metric; the archive reports their counts.
- Repeated profiles give some sequences greater weight in nucleotide-weighted
  MAE, so macro-sequence MAE is reported as a secondary robustness metric.
- ViennaRNA MFE supplies one predicted secondary structure and omits ensemble
  uncertainty and pseudoknots.
- CUDA attention emitted a deterministic-algorithm warning under
  `warn_only=True`; fixed seeds improve repeatability but do not guarantee
  bitwise-identical GPU reruns.

## Historical experiments

Early single-split experiments are retained in
[`experiments/experiment_notes.md`](experiments/experiment_notes.md) as a
development record. They used a different padding implementation and evaluation
protocol and are not comparable with, or used to support, the current model
ranking.

## Near-term work

1. Complete the source-version and development-exposure evidence described in
   the [data-version audit](docs/data_version_audit.md), without changing the
   frozen V18 model choice.
2. Follow the [frozen final-test protocol](docs/final_test_protocol.md). Keep
   final evaluation locked until its cohort, exclusion audits, and access gate
   meet that protocol's conditions.
3. Explain the verified development results, failed approaches, and limits in
   a short report that distinguishes model selection from independent testing.

A small-model ViennaRNA comparison or probe-by-nucleotide error analysis is a
possible later exploratory study, not a requirement for this frozen evaluation.
It would need its own declared protocol and must not feed model changes back
into the frozen test. Reverse-complementing an RNA changes the molecule and
can change folding and probe response; it is not an augmentation that preserves
measured reactivity labels.

## References

- Stanford Ribonanza RNA Folding Competition:
  https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding
- Lorenz et al. (2011), *ViennaRNA Package 2.0*, Algorithms for Molecular
  Biology 6, 26.
- Vaswani et al. (2017), *Attention Is All You Need*, NeurIPS.

## License

Code is released under the [MIT License](LICENSE). Ribonanza competition data
are not redistributed and remain subject to their original terms.
