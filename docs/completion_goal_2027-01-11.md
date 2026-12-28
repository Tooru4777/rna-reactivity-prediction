# Final-test readiness v1: completion goal

Set on 2026-12-28 (Asia/Taipei). Target date: **2027-01-11**.
Planning allowance: approximately eight hours per week, sixteen hours total.
This is a readiness milestone; an independent final-test score is not its
acceptance criterion. Research decisions and final-test access remain frozen.

## Completion record

**Delivered: 2026-12-28.** The readiness assessment is complete, ahead of the
planning target. Formal independent testing remains **NO-GO**. This completion
does not mean a final-test score exists or that missing research prerequisites
have been implemented.

| Acceptance item | Verified delivery |
|---|---|
| PR #3 merged | Main merge `30aca6be255e25cbd3f6b799d8d1d51b6a7e00c5` was confirmed through GitHub. |
| Recovered members preserved | V9/V10 and V17/V18 full private originals and fingerprints match; V4 reconstruction is separately recorded without claiming full clearance. |
| All earlier versions addressed | [History inventory](development_history_inventory_2026-12-28.json) covers V1–V18 and three local inputs, with named unresolved items and next actions. |
| Bounded GPU outcome | Version 2 completed the full 12-run, seed-42, one-epoch grid on T4 x2; V18 fingerprints match, outputs are non-reportable/CV-only, and test results are empty. [Validation receipt](gpu_smoke_v2_validation_2026-12-28.json). |
| Reviewable package | Draft PR #4 includes the readiness report, compact recovery/execution receipts, exact commands and pinned commits, and short English summary. Raw sequences and checkpoints stay private. |
| Formal testing decision | [Readiness review](final_test_readiness_2026-12-21.md) gives NO-GO with VERIFIED/MISSING prerequisites and concrete research next steps. |

Version 1's cancellation/empty-log evidence is preserved. The first bounded
retry succeeded, so no further retry is needed. Runtime/dependency warnings and
the distinction from frozen-checkpoint replay remain explicit in the record.

## Original deliverables and acceptance

1. **Reviewed history inventory.** Preserve recovered V9/V10 and V17/V18
   complete memberships and hashes, plus per-run lineage. Give every earlier
   run an evidenced classification or a named unresolved item. Do not treat
   an empty log, a failed GPU request, or a partial union as complete history.
2. **Verifiable GPU plumbing outcome.** Use the already-exposed V18 cohort and
   frozen manifest only. A passing smoke needs the correct source/cohort hashes,
   verified GPU allocation, twelve seed/split/control results, one-epoch budget,
   `reportable=false`, and empty test results. Allow at most two additional
   bounded attempts after the cancelled first submission. Preserve failed
   attempts and identify unsupported explanations as unknown. If external
   execution remains unavailable, record that evidence and keep status NO-GO.
3. **Reviewable project package.** Publish a draft PR with the readiness report,
   compact execution/recovery receipts, exact commands and commits, and a short
   English research summary. Keep source sequences and checkpoints private.
4. **Explicit final-test decision.** Mark each prerequisite for the metadata-only
   selector, exclusion receipts, cohort lock, fail-closed gate, fixed-checkpoint
   evaluator, and protocol-specific bootstrap as verified or missing. GO needs
   all of them and complete reviewed history; any unresolved prerequisite
   produces NO-GO with a concrete next action. A completed readiness report may
   conclude NO-GO without pretending the independent evaluation is complete.

## Work sequence

- **By 2027-01-04:** deliver the application-facing development summary, update
  GPU execution evidence, and inventory the remaining historical runs. Limit
  archival recovery work to a stated timebox; retain unresolved evidence.
- **By 2027-01-11:** publish the consolidated readiness package and its GO/NO-GO
  decision. Scope later implementation from the evidenced missing components,
  instead of adding architectures or rerunning model selection.

No minimum MAE, improvement percentage, leaderboard rank, or favourable test
outcome is required. Negative or incomplete evidence must remain visible.
These are planning dates, not a guarantee of Kaggle availability or an
automatically scheduled reminder.
