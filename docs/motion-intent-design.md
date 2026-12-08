# MotionIntent and Structure Correction Design

Status: contract proposal, offline-only. No model API is called by this stage.

## Data flow

`official Structure JSON -> Structure Correction Candidate (optional) -> explicitly selected structure revision -> MotionIntent Candidate -> independent review`

Official `metadata.json`, `kinematic.json`, segmentation and other model outputs remain the only prediction authority. Neither candidate document edits those files or mutates `structure.json` in place.

## Structure correction candidate

Schema: `ai4d/schemas/structure_correction.schema.json`.

A correction candidate is an immutable, reviewable proposal against one exact Structure JSON and joint snapshot. It may propose changes only to an allowlisted structural field: joint axis, axis reference point, range, type, or parent/child association. Every proposal records the official value, proposed value, units, evidence references, rationale and uncertainty. Generator identity and prompt version are required when produced by a model.

Candidate creation and numerical/schema validation do not approve a correction. Only an identified human reviewer may set `approval.status` to `accepted`. Acceptance creates a separate derived structure revision referencing the original file/hash and candidate ID. It never changes official raw predictions. Rejection and supersession are recorded, not deleted. The ordinary structure planning gate remains independent and must still be completed for the selected revision.

For visual API use, evidence should refer to the exact input images/mesh render and view/camera metadata. A model's visual impression alone is not measurement evidence for a 3D axis or point; geometry-derived measurements and human confirmation are needed for coordinate corrections.

## MotionIntent candidate

Schema: `ai4d/schemas/motion_intent.schema.json`.

The initial deterministic kind is `single_hinge_oscillation`, with exactly one coordinated target joint. The source pins the exact Structure JSON hash, model fingerprint, selected revision (`official` or `human_corrected`), and accepted correction IDs. It records phase endpoints in radians, an optional period or frequency with provenance/assumptions, joint phase offset/amplitude scale and sampled positions, unresolved questions, generator identity, and validation results.

Missing timing data remains null with source `unspecified`; it is never silently invented. A model-suggested value remains explicitly labeled as model-suggested and uncertain. Every target joint must be checked against the selected revision's type and range; invalid, inverted, missing, or unreviewed structural parameters cause validation failure or an unresolved question, not an automatic repair.

The intent's phase start/end and each coordinated joint's `positions_rad` trajectory samples are checked against the selected joint's `range_rad`. The offline validator rejects missing/inverted ranges, unknown joints, non-revolute targets and duplicate joint entries. This is a sample-level bounds check, not a proof that an interpolated continuous trajectory, velocity, acceleration or physical motion is feasible.

MotionIntent validation is syntactic/constraint validation only. It does not establish physical feasibility, magnetic response, printability, or human approval. Its approval is independent from structure correction and structure review. `device_ready` and `device_command_generated` remain false; no G-code, PWM, current, field-strength, or device instruction belongs in this contract.

Offline entry points are `validate_candidate_file()` for either candidate schema, `validate_motion_ranges()` for in-memory range checks, and `validate_motion_candidate_files()` for combined MotionIntent file/schema and selected-structure range validation. Validation results are returned separately; candidate approval is not mutated.

## Model API boundary

No provider or model is selected yet. The future adapter should use a provider-neutral interface and request schema-constrained JSON. It receives only the minimum required structure and explicitly selected visual evidence. It returns candidate documents; deterministic code validates them, and a human reviews them. Provider selection follows a small comparison on the same fixtures: schema-valid rate, grounded field references, visual/coordinate error, latency, price, data retention and rate limits. No secret or full project history is sent by default.
