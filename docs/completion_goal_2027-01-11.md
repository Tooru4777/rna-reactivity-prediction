# Final-test readiness v1: completion goal

Set on 2026-12-28 (Asia/Taipei). Target date: **2027-01-11**.
Planning allowance: approximately eight hours per week, sixteen hours total.
This is a readiness milestone; an independent final-test score is not its
acceptance criterion. Research decisions and final-test access remain frozen.

## Deliverables and acceptance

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
