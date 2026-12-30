# RNA reactivity prediction: development summary

This self-directed learning project studies nucleotide-level DMS and 2A3 chemical
reactivity using the Stanford Ribonanza dataset. Reactivity is informative about
RNA structure; it is not a measured 3D structure or a direct assay of therapeutic
efficacy.

The development question is whether predicted ViennaRNA secondary-structure
features improve sequence-model predictions under audited validation splits.
The corrected-source cohort contains 1,000 unique RNAs, 1,781 eligible profiles,
and 176,351 measured targets. Source and complete cohort fingerprints were
reconstructed and matched the V17/V18 archives.

The V18 extended-budget experiment compares four variants across three training
seeds and three split strategies. On the fixed similarity-clustered CV set,
real ViennaRNA features achieved mean clipped MAE 0.204259, compared with
0.220151 for Bi-LSTM, 0.228237 for zero structure channels, and 0.230184 for
position-shuffled channels. These are development model-selection results;
they are not independent-test estimates or proof of a biological mechanism.

The main methodological lessons were to audit repeated-sequence overlap,
exclude padded and missing targets, distinguish prediction clipping during
training from evaluation, and preserve data/version lineage. Historical OLD-data
benchmarks remain separate from corrected-data experiments.

A bounded GPU plumbing check subsequently completed twelve one-epoch runs on
the existing development cohort using two T4 GPUs. Source/cohort fingerprints
matched V18, all diagnostics were CV-only and test results were empty. This is
engineering validation, not another performance headline or independent test.

The model choice is frozen. If the prerequisites pass, the frozen evaluation
plan specifies reusing three fixed V18 checkpoints against a train-only median
baseline. Complete historical exposure
review and a separate metadata-only cohort builder, access gate, evaluator,
and specified cluster-bootstrap implementation remain prerequisites. A tested
metadata eligibility/profile-ordinal precursor is now implemented; it has not
selected or certified a final cohort. The
search-receipt component also passed pinned-MMseqs2 synthetic engineering checks;
it has not established real-cohort independence. The
metadata/exclusion/ranking join now preserves all selected profile ordinals on
synthetic fixtures, without approving history, formal size/cluster floors or
final access. Synthetic all-vs-all connected components and singleton retention
also match the frozen trailing-LF cluster-ID definition, while real-cohort
cluster evidence remains pending. Numeric-floor and cohort-lock dependency checks
now pass generated fixtures and reject formal access; they do not implement the
production gate or validate real history, model/feature or target dependencies. The
[readiness review](final_test_readiness_2026-12-21.md) records the evidence and
missing work; the [completion record](completion_goal_2027-01-11.md) documents
the delivered readiness milestone. The [execution update](execution_progress_2026-12-29.md)
records subsequent history recovery and implementation work.
