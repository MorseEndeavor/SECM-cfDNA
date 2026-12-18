# 0.11.3 joint-workflow-2-perf1 (2026-11-27)

- Add a verified compiled sklearn tree backend, portable Python fallback, larger scoring batches and bounded immutable scorer reuse.
- Add sample-level reconstruction processes with per-process annotation reuse, depth-based task assignment, checked completion markers and sample resume.
- Schedule complete joint encoder inference tasks in separate processes; keep residual cohorts intact and reduce results in frozen order.
- Add execution timing files; retain existing joint references, transformed bundles, statistical settings and grid inference.
- Validate unchanged predictions/score bins, posterior arrays, fragment weights and complete regional/TE reconstructions. See docs/performance_v0113.md for synthetic benchmarks and limitations.
# 0.11.3 joint-workflow-2 (2026-11-25)

- Restore extract / train-reference / transform / infer / separate as the primary workflow.
- Cache raw 15-dimensional features; train jointly with donor-crossfit HGB interactions.
- Freeze per-encoder integer calibration banks and stage/patient-excluded views.
- Reuse the established inference engine within each encoder: off/shared/hierarchical batch models, multinomial/DM, reference contamination, reference/residual unknown components, known independent physical spikes, parallel grid integration and checkpoints.
- Shared batch calibration now explicitly uses three polynomial joint-score axes; it is not the old raw-feature technical basis.
- Retain paired CC references separately, held out of target encoder training and activated only by paired/auto matching.
- Average component posteriors and fragment allocations; recompute credible intervals from the final posterior mixture.
- Use authoritative row-aligned fragment posterior files directly with separate and preserve regional/TE reconstruction.
- Add joint reference audits, immutable model links, run identity checks and disk-backed allocation accumulation.
- Main defaults: joint extraction, shared batch, unknown off, contamination off; CLI example explicitly specifies likelihood and remaining inference settings.
- No additional length likelihood or Gaussian smoothing. Piecewise predictions remain possible; no real-data superiority claim.

# Earlier 0.11.3 revisions (superseded primary workflows)

- joint-crossfit-1 exposed train-joint-reference / infer-joint without the complete original inference modules. Those CLI entry points are replaced by the five-step workflow above.
- Earlier continuous-length implementations remain as explicitly selected baseline feature profiles and Python compatibility APIs; their cached models cannot be migrated into the full joint primary workflow.
- Existing categorical inference and reconstruction definitions are retained for controlled old-model comparisons.

