# Independent final-test readiness

Synthetic floor/dependency rehearsal, 2026-12-30: [numeric floors and cohort lock](synthetic_lock_gate_2026-12-30.md)
now recomputes the exact 1,000-RNA, per-assay unique-RNA and cluster floors, hashes
ten required artifacts/dependency edges, and replays raw selection/cluster/boundary
evidence. A generated fixture passed eleven pinned-tool searches and Windows
revalidation; unresolved fixture history and formal-access requests were rejected.
52 new tests passed. This is not a production gate or real-history approval;
model/feature dependencies, target schema, evaluator and bootstrap remain pending.

Synthetic cluster update, 2026-12-30: [all-vs-all/components/singletons](synthetic_test_clusters_2026-12-30.md)
now validates complete member rosters and the frozen trailing-LF cluster IDs.
Pinned-tool execution kept the three selected synthetic RNAs as singletons and
formed a separate three-member chain plus a singleton in the positive control.
Six profile mappings and cross-platform cluster bytes match; 22 new tests passed.
Legacy development IDs are unchanged. Formal floors, real cohort evidence,
complete history, lock/gate and evaluation remain missing; status stays NO-GO.

Further synthetic integration, 2026-12-30: [metadata/exclusion/ranking join](cohort_selection_fixture_2026-12-30.md)
now anchors the full eligible pool to both search directions, unions exact and
similarity exclusions, applies the frozen ranking prefix and preserves every
selected eligible profile/ordinal. Pinned-tool execution and cross-platform JSON
replay passed on an internally generated fixture; 15 new tests passed. This is
not a real final cohort: formal sample/assay/cluster floors, complete history,
lock/gate and evaluation remain missing.

Implementation update, 2026-12-30: a [search-receipt contract](search_receipt_contract_2026-12-30.md)
now revalidates pinned tools, exact argv, artifacts, the exclusion pair and all
eight boundary directions. Final-code execution on three synthetic RNAs passed
ten directed searches and cross-platform artifact revalidation; 47 new fixture
tests passed. Real cohort/exposure evidence, clusters, lock/gate and evaluation
remain incomplete. This does not unlock formal testing.

Review date: 2026-12-21 (Asia/Taipei).
Status update: 2026-12-28 (Asia/Taipei).

Follow-up, 2026-12-29: [execution update](execution_progress_2026-12-29.md).
Version-specific logs/entrypoints now resolve the logged pre-run failures of
V11/V13/V14; ten original-kernel versions and local access classifications remain
unresolved. A metadata eligibility/ordinal precursor has fixture coverage, but
no eligible final manifest has been created. Overall status remains NO-GO.
Earlier dated evidence descriptions below are retained as audit history.

Further member/access review: V12's complete 1,000-member set matches V9/V10;
V15's complete 256-member set is verified and is a subset of V18. V16's original
full member set/source fingerprint remains unavailable. Pinned code and logs
establish target-finiteness weighting before V15/V16 cluster allocation, separate
from full-source incidental parsing and model fitting. See the
[three-version review](v12_v15_v16_review_zh-TW.md). The known union remains 1,941
RNAs and incomplete; global parser classification remains pending.

Subsequent bounded backup search did not recover V16 originals. V5/V7/V8
candidate metadata recipes reproduce reported counts, but missing original
checkout/member fingerprints remain unresolved; four named local reports are
now associated with two available fixture inputs. See the
[remaining-history follow-up](remaining_history_followup_zh-TW.md). No candidate
reconstruction is promoted to verified historical membership or final access.

**Status: execution remains locked.** The model choice and research design are
already frozen; the complete exposure history, independent cohort, auditable
search receipts, and protocol-specific evaluator are not yet complete. This
document records execution prerequisites for the
[existing protocol](final_test_protocol.md), not a change to its research
question, checkpoints, thresholds, or success criterion. It does not authorize
final-test access or promise a completion date.

## Current decision and acceptance state

**Independent final-test decision: NO-GO.** The historical-access review is
incomplete and the independent execution components are not implemented. This
decision does not negate the archived development results. The readiness-v1
milestone is delivered on 2026-12-28: GPU version 2 completed and passed the
declared smoke checks. This is completion of the readiness assessment, not
completion of the independent final test.

| Requirement | State | Evidence or next action |
|---|---|---|
| PR #3 merged | VERIFIED | Main merge `30aca6be255e25cbd3f6b799d8d1d51b6a7e00c5`. |
| V9/V10 and V17/V18 full members preserved | VERIFIED, partial history only | Private membership hashes and the [recovery receipt](exposure_recovery_2026-12-21.json); [reproducible OLD recovery](old_membership_reproduction_2026-12-28.json). |
| Every original kernel version inventoried | VERIFIED as an inventory, not clearance | [Version-by-version inventory](development_history_inventory_2026-12-28.json) covers V1–V18 and three local inputs. |
| Complete reviewed exposure set E | MISSING | V2/V3/V4/V5/V6/V7/V8/V12/V15/V16 and local/parser classifications remain unresolved; recovered members alone do not establish complete history. |
| Metadata-only new-cohort selector and complete exclusion receipts | PARTIAL implementation; formal evidence MISSING | Metadata eligibility/ordinals and a synthetic-tested search-receipt contract exist. Complete reviewed-history integration, actual cohort evidence and selection remain missing. |
| Locked independent cohort and validated access gate | PARTIAL synthetic rehearsal; formal gate MISSING | Cohort dependency/numeric-floor checks are tested on generated data. Real history/source approval, model/feature dependencies and production access remain unverified; keep the hard lock. |
| Fixed-checkpoint evaluator and specified primary bootstrap | MISSING | Verify a separate implementation on fixtures; do not enable the dormant retraining branch. |
| GPU plumbing acceptance | VERIFIED, non-reportable development smoke | Version 2 completed 12 one-epoch runs on T4 x2, matching V18 source/cohort fingerprints, with empty test results. See the [validator receipt](gpu_smoke_v2_validation_2026-12-28.json) and [execution receipt](gpu_smoke_attempt_v2_2026-12-28.json). Version 1's cancellation evidence is preserved. |
| Reviewable package | VERIFIED, draft | Draft PR #4 contains the report and summary; [recorded commands](execution_commands_2026-12-28.md) pin submissions, recovery and actual smoke acceptance. |

The next research action is to resolve or review the remaining historical
evidence, then implement the listed independent-evaluation prerequisites.
No additional GPU retry is needed. The [milestone completion record](completion_goal_2027-01-11.md)
distinguishes the delivered readiness assessment from the still-locked formal
evaluation.

The consolidated local CPU suite now passes 207 tests, including the new
metadata-only membership recovery and smoke-artifact validator. The OLD
membership command was executed against the actual downloaded ZIP; the smoke
validator was then executed successfully against the completed GPU outputs.
The actual artifact verification, rather than test fixtures alone, supports
the smoke acceptance.

## Evidence already available

| Item | Verified evidence | What it does not establish |
|---|---|---|
| Corrected-current source | The complete 2,364,840,039-byte CSV was hashed again and matches `527fbcd94ea474054a08346df356ed29381cf2ecb41a84149d8f62c4865a1684`. Reconstructed V17/V18 development cohort fingerprints match the archives. | Source identity does not establish a new independent test or complete development history. See the [data-version audit](data_version_audit.md). |
| Selected V18 weights | The actual original real-ViennaRNA checkpoint files for seeds 42, 123, and 2026 were recovered and rehashed; all match the full hashes in the [freeze manifest](research_freeze_2026-11-08.json). | File integrity does not validate a new runtime or authorize training, refitting, ensembling, or test access. |
| MMseqs2 executable | The original binary was recovered, its hash matches the frozen `01d0d7ea577d111743cca75740ee7c0200aebeaa64161e12a37ca9f1a4bdc73f`, and its version query successfully returned `18-8cc5c+ds-1` in local WSL. | Availability of that exact binary and its dependencies in the eventual evaluator runtime still needs verification. Historical search outputs are not new-test receipts. |
| V17/V18 membership | All 1,000 development sequences have been recovered into a private membership artifact, with matching membership digest and frozen assignment IDs. | This is a recovered subset of history, not a completed exposure registry. All 1,000 are exposed, including members named `test` in development manifests. |
| Test-access lock | The current `final-eval` entrypoint rejects execution before final-test access. | Its dormant downstream training and selection path is not a compliant fixed-checkpoint final evaluator. The lock must remain. |

No original training needs repeating just to recover these verified assets.
The next dependency is exposure-history completeness.

## Exposure history to recover and register

The registry must identify every run's code/source lineage, complete members,
exposure type, and recovery evidence. Store sequence digests and private
membership artifacts with their checksums; do not publish raw sequences or
personal filesystem paths in this report. Unknown history stays unresolved,
and unresolved history blocks final-cohort construction.

| History | Current evidence | Required recovery or classification |
|---|---|---|
| V17 and V18 | Complete 1,000-sequence membership is saved privately and digest-checked. | Integrate the recovered membership and run provenance in the formal registry, retaining both versions' lineage even if members coincide. |
| V9 and V10 | Complete membership was recovered from a fresh official OLD download using only `sequence` and `SN_filter`, original first-occurrence order and sampling seed 42. All 1,000 sequences match the full recorded `94fdb9d6...` fingerprint; they have 1,820 eligible profiles. | Register the recovered private membership and provenance. The new download's source hash was not recorded by the original runs and must not be retroactively presented as their measured source-file hash. No OLD target values were parsed or verified. |
| V5 | Logs show training on 309 unique sequences and 560 profiles. | Recover its full members and lineage. Do not omit this earlier training cohort merely because later archives are available. |
| V4 | Metadata reconstruction recovered 974 unique sequences/profiles and split counts 681/146/147, matching the saved report. | Review source lineage and actual access stage. A later GPU failure alone does not settle exposure classification; counts are not an original membership fingerprint. |
| V2, V3, and V6 | Available logs are empty arrays (`[]`). | Inventory metadata, versions, input attachments, outputs, and other execution evidence. An empty log is not proof that no sequence was exposed. |
| V7 and V8 | Both versions are inventoried as unresolved; no version-specific local execution evidence was located. | Obtain execution/source/input evidence and determine whether complete members can be recovered. |
| Other local 1,000-row slice | An all-2A3 cohort has a different digest prefix, `e851d3`. | Register its own membership and actual use. It is not the 1,000-sequence V9/V10 cohort and cannot fill that gap. |
| Small smoke fixtures | Separate 12-row and 20-row fixture inputs are available for registration. | Record their members, source, and actual training/evaluation use; deduplicate the union while retaining provenance. |
| This review and GPU simulation | Provenance reconstruction and the already-exposed-data simulation are additional history. | Record their actual input and target-parsing scope, artifacts, and access purpose. Do not describe them as independent testing or as completion of older missing history. |

The [metadata-only recovery receipt](exposure_recovery_2026-12-21.json)
records the newly retrieved OLD file: 2,370,449,283 uncompressed bytes, 1,643,680
rows, SHA-256 `de5411f82c0d0f833f7fa8b344a2013c65fa78c8ce4a5d8588da50aa71ad4602`.
The complete private sequence membership was saved under ignored outputs and
its artifact hash is in the receipt. Only sequence membership was recovered;
this does not compare historical targets or complete the earlier-run inventory.

The recovered V9/V10 and V17/V18 memberships have a union of 1,941 unique RNAs.
That partial union and its provenance are saved privately, with hashes in the
same receipt. It is explicitly marked `history_complete=false` and cannot be
used as the complete exclusion set `E`.

The current development loader parses reactivity columns in streaming chunks
of the full CSV before retaining the selected development members. The earlier
source audit used that loader too. This is incidental parsing during cohort
reconstruction, not evidence that every candidate RNA was used for fitting or
model selection, or that its prediction/error was inspected. It nevertheless
differs from the strict metadata-only access required for final-cohort
construction.

The complete-history review must record the actual fields and rows parsed,
retained development members, purpose, downstream computations, inspected
outputs, and the evidence supporting its exposure classification. Neither
automatically adding the whole pool to `E` nor silently treating this access as
irrelevant resolves that review. No clearance is implied while classification
is incomplete. The new final-cohort builder must not use this target-parsing
development-loader path, and this note does not amend the frozen exposure or
access criteria.

Once every run is accounted for, freeze the deduplicated exposure set `E`, its
per-sequence provenance, registry checksum, and sorted SHA-labelled FASTA.
The [machine-readable inventory](development_history_inventory_2026-12-28.json)
adds explicit classifications for every original version, including V1 and
V11–V16. V4 membership was reconstructed from the first 1,000 OLD metadata
rows: 974 eligible sequences/profiles and split counts 681/146/147 match its
saved report. Its source/access lineage still requires review; this is not
clearance of complete history.

Completeness requires a recorded review decision, not just a non-empty file or
the presence of V17/V18 membership.

## Implementation still needed

| Area | Existing gap | Required deliverable before test access |
|---|---|---|
| Metadata-only candidate construction | The existing similarity-manifest builder reads target columns and uses measured-target counts for allocation. It is a development tool, not the final candidate selector. | A separate path must parse only the permitted metadata before lock, preserve source row ordinals and legitimate repeated profiles, and apply the frozen quality, alphabet, length, assay, hash-ranking, and feasibility rules. No candidate target, missingness, prediction, or error inspection may guide selection. |
| Complete development exclusion | A fixed V18 train/CV split alone omits older development exposure. | Search **all metadata-eligible candidates to complete `E` and `E` to all candidates**. Exclude the union of qualifying candidate hits, then rank the remaining candidates deterministically. Archive both directions and the exclusion ledger. |
| Selected-cohort audits | The existing development manifest does not contain the required independent-test evidence. | Audit selected test to `E` and `E` to selected test, plus all six directed boundaries among fixed V18 train, CV, and the new test. All required boundary searches must complete with zero qualifying hits. Run the frozen all-vs-all search inside the selected test to construct bootstrap connected components, including singletons. |
| Search execution and receipts | Historical helpers do not implement the frozen receipt requirements. A separate contract and synthetic runner now retain/revalidate exact parameters, binary/version, FASTA/TSV/logs, exit status and all specified directions. | Integrate the tested component with independently reviewed metadata/complete E and produce real-cohort evidence only under the prescribed prerequisites. Synthetic receipt consistency is not final-test clearance. |
| Cohort lock and access gate | Required execution-artifact hashes remain pending. | Lock source, complete exposure registry, candidates, exclusions, selected sequences/profiles, row ordinals, test clusters, and all audit receipts before any selected-target parsing or model evaluation. Validate the whole dependency chain and fail on missing or mismatched evidence. Keep the original freeze documents unchanged; record execution artifacts separately. |
| Fixed-checkpoint evaluator | Removing the current hard lock would expose a downstream path that can retrain, refit baselines, and select models/checkpoints. | Implement an independent evaluator that loads exactly the three frozen weights, uses the frozen per-assay median/mean constants, and performs inference with the declared features and masks. It must have no training, baseline fitting, model selection, replacement sampling, or seed/epoch selection. Verify weights and feature provenance before access. |
| Protocol-specific statistics | Existing bootstrap code groups by seed and uses a different RNG/draw structure. | Implement the frozen three-seed primary statistic and one shared cluster-resampling stream, as detailed below. Do not reuse historical development confidence intervals as final-test evidence. |
| Verification fixtures and execution records | The presence of a lock is not evidence that a future unlock is correct. | Test metadata isolation, dependency/hash failures, incomplete history/directions, malformed search output, zero-hit receipts, canonical cluster construction, fixed-baseline inference, and the statistic on small known fixtures. Record target-access and result-artifact provenance for the eventual formal evaluation. |

The bootstrap must use `numpy.random.Generator(numpy.random.PCG64(17029))`,
10,000 replicates, canonical cluster ordering, and the same draws for the
model, median baseline, and absolute model interval. Pool each RNA's profiles,
then average its error numerators across the three checkpoints before summing
within clusters. Recompute numerator and denominator from each cluster draw;
training seeds are not independent biological sampling units. The sole primary
contrast is median-baseline MAE minus the mean of the three checkpoint MAEs,
not MAE of averaged predictions. Use the frozen linear-quantile rule and retain
the draws checksum. Numerical fixtures must cover unequal profile counts,
unequal cluster sizes, and distinct errors across seeds.

## Order of execution

1. **Complete the history.** Recover and classify the missing runs, register
   all already-exposed members, and freeze reviewed `E`. Until then, do not
   create an eligible final-test manifest.
2. **Construct and lock metadata-only independence evidence.** Verify the
   source and MMseqs2 runtime; perform both full-pool exclusion directions,
   deterministic selection, selected-cohort and six-boundary audits, and
   all-vs-all cluster construction. Check all frozen feasibility floors.
   Missing evidence, search failure, or an insufficient pool stops this stage;
   it does not justify changing thresholds or replacing members.
3. **Verify the gate, evaluator, and statistics on fixtures.** Keep development
   code and new-target access separated. Check frozen weights, baselines,
   feature details, masks, dependency receipts, and failure behavior without
   inspecting candidate test targets. Freeze the execution implementation and
   receipts before unlocking.
4. **Run the formal evaluation once prerequisites pass.** Parse only locked
   profiles' targets, apply the frozen schema checks, and evaluate the three
   fixed checkpoints and baselines. Archive access records, denominators,
   predictions/errors, metrics, shared-draw bootstrap outputs, and checksums.
   A target/schema failure stops the evaluation; do not replace the sequence
   or turn a failed superiority result into another selection round.

Runtime and fixture work can proceed while history is recovered, but it cannot
bypass the complete-history dependency or unlock a new cohort.
The readiness plan timeboxed archival retrieval to four hours within its
sixteen-hour allowance. Unrecovered evidence stays explicitly
unresolved after that timebox; it does not become clearance or a reduced
definition of complete history.

## Authorized GPU simulation

**Status on 2026-12-28: version 1 is `CANCEL_ACKNOWLEDGED`, not a successful smoke.**
The only retrieved log is the two-byte empty event array `[]`; no completed
evaluation, actual GPU allocation, or successful test-isolation check can be
verified. The available evidence does not identify the cancellation cause or
prove that no data were parsed. The [attempt receipt](gpu_smoke_attempt_v1_2026-12-28.json)
preserves that distinction.

Version 2 was submitted on 2026-12-28 as the first of at most two additional
bounded attempts, using commit `d72bff2adb3604203f9e1a7a365099810b78cd0b` and
the same 1,800-second limit. It was observed `COMPLETE` at 13:24:54 UTC on
2026-12-28 and its downloaded outputs passed the versioned smoke validator.
Its [execution receipt](gpu_smoke_attempt_v2_2026-12-28.json) now records the
actual allocation, output hashes and validation result. Source discovery probes only three known
mount locations or an explicit `RNA_DATA_PATH`, and logs its start before
discovery. This avoids recursively enumerating the large competition tree;
it does not establish why version 1 was cancelled. The complete local CPU
suite passed 176 tests for this change.

The server-persisted version-2 source and metadata were also downloaded and
checked against the exact pinned runner plus Linux-staged settings. The
[submission verification receipt](gpu_smoke_v2_submission_verification_2026-12-28.json)
records matching source bytes, private status, the requested T4 shape and the
sole competition attachment. That earlier receipt verifies submission
provenance only; the later execution and validation receipts establish the
bounded run's successful completion.

The configured simulation is a
non-reportable plumbing check using only the already-exposed 1,000-sequence
V18 development cohort and its frozen development similarity manifest:

- seed 42, one epoch;
- four Transformer controls: sequence-only, real ViennaRNA, shuffled
  ViennaRNA, and zero structure channels;
- row-random, exact-sequence-grouped, and similarity-clustered splits: 12 short
  training runs in total;
- CV-only evaluation, `reportable=false`, and empty test-result tables;
- fresh smoke outputs stored separately from the three selected V18 weights.

Both attempts use the private kernel
[`tooru4777/rna-reactivity-readiness-smoke`](https://www.kaggle.com/code/tooru4777/rna-reactivity-readiness-smoke),
with version 1 pinned to `e97b1f1ff1606c1e5d82ed6299c0716d8996b3f4` and
version 2 pinned to `d72bff2adb3604203f9e1a7a365099810b78cd0b`. Each request specifies
`NvidiaTeslaT4` and a 1,800-second run limit. Submission used Kaggle CLI 2.2.5
in an isolated environment; the legacy 1.7.4.5 environment was left unchanged.
The helper now uses the supported accelerator parameter rather than patching
an SDK constructor. Its staging and request contracts passed offline tests;
the complete local CPU suite passed 168 tests before submission.

The accepted outputs contain the complete 12-run grid, only seed 42 and epoch
1, 1,000 unique RNAs, 1,781 profiles, matching V18 source/cohort/frozen hashes,
two actual Tesla T4 GPUs, and enabled DataParallel. Nine partition-labelled
CSV artifacts contain CV rows only; test-result tables and test-score fields
are empty. An independent recheck of error numerators/denominators and
macro-sequence values agreed within approximately `1.3e-8`.

The log has 238 events ending at 231.482 seconds from the execution origin and
ends with the smoke audit passing and outputs ready. It has no detected fatal
traceback/OOM marker. It does retain six dependency-conflict messages for
other image packages, a non-deterministic attention warning, and syntax
warnings. These caveats are recorded rather than described as a warning-free
or clean-environment run.

The smoke used Python 3.13.16 and Torch 2.11.0+cu130, whereas V18 archived
Torch 2.10.0+cu128. It trained fresh one-epoch controls on known development
data; it did not replay the three frozen final predictors. The V18 environment
archive does not contain the newer model-details/structure-output fingerprints,
so this smoke does not certify frozen-feature replay either. A validated
fixed-checkpoint evaluator and feature/runtime provenance remain prerequisites.

This successful bounded run establishes that the development plumbing executes
in its recorded runtime. It does not complete exposure history, validate a new
independent cohort, certify the missing fixed-checkpoint evaluator/bootstrap,
demonstrate convergence, or supply a final-test score.
