# Inference Result Correction Workflow

Status: implementation target and design review, 2026-11-17. This document does not change the running Web or official Instruct-Particulate service.

## Goal

From a completed official inference run and its human review, one Web action should produce a complete, persisted, reviewable correction candidate:

- independent audit of the seven structure checks, with evidence and human/engine disagreements;
- batch joint corrections with before/after values and reasons;
- candidate `Structure JSON`, annotated parts/axes GLB, corrected animated GLB, and before/after review images;
- post-build validation report and source/output hashes;
- a browser comparison view that keeps original assets visible beside candidate assets.

This action creates a candidate only. It never changes official raw outputs, `structure.json`, the human review record, or a previously accepted revision. Passing geometric checks is not physical validation or approval. An identified human must explicitly accept or reject the complete correction candidate; planning review remains a separate gate. Device readiness and device commands remain false/out of scope.

## User Flow

1. The user completes the existing seven-item human review and records the reviewer, notes, and checks.
2. In the same inference task, the user selects **Generate correction candidate**. The server pins the exact structure hash, model fingerprint, official output directory, review-record hash, source GLB hashes, fixer version, options, and request ID.
3. A background job copies only the required source artifacts into a new, isolated job input directory and runs the correction engine with an output directory under the AI4D-owned review-candidate root. It never points the engine output at the official run directory.
4. The job audits all checks, compares its findings with human review, proposes only supported geometric changes, rebuilds derived assets, and runs post-build checks. Missing evidence or unsupported cases produce an incomplete/needs-manual-review result; they must not be reported as passing.
5. The Web UI restores the job and candidate after refresh. It displays original and corrected Structure values, reports, evidence, both static GLBs, both animations, image comparisons, and asset-generation/validation status. Missing artifacts are explicitly shown as not generated.
6. The reviewer accepts or rejects the whole batch with identity and notes. Acceptance writes a new immutable revision referencing all source hashes and candidate artifacts. Rejection remains recorded. Neither action edits the source files.
7. Any downstream planning step must explicitly select the accepted revision and pass its own existing review gate.

## Candidate and Job Records

Persist a job manifest separately from source and generated artifacts. At minimum it records:

- job/candidate ID, lifecycle state (`queued`, `running`, `candidate_ready`, `needs_manual_review`, `failed`, `accepted`, `rejected`, `stale`), timestamps and sanitized error details;
- canonical source paths and SHA-256 hashes for `structure.json`, `human_review.json`, `mesh_parts_with_axes.glb`, `animated_textured.glb`, metadata/kinematic inputs, and any unit/geometry validation report;
- model fingerprint, coordinate-system name, declared unit, inferred GLB unit/scale, scale evidence, and fixer package/version/hash/options;
- complete audit and fix reports, per-check results, per-joint original/proposed values, evidence, uncertainty, decisions and unresolved issues;
- generated asset paths/hashes, independent validation results, reviewer decision and immutable revision path.

The current `StructureCorrectionCandidate` schema is single-joint and cannot represent a batch, audit checklist, asset set, or build/verification lifecycle. Define a separate versioned batch-candidate contract; do not overload the existing schema or use a model response as the geometry engine's authority. The deterministic fixer produces numeric proposals and assets; a vision model may explain/review evidence, but any model-suggested values remain separately labeled and cannot bypass deterministic checks or human approval.

## Web Integration

- Add a correction-job API with strict `OUTPUT_ROOT` containment, source-file allowlists, input size limits, unique job directories, and no client-selected executable or arbitrary output path.
- Run the CPU-bound process outside the HTTP request thread, with bounded concurrency, timeouts, cancellation/state reporting, disk quota/retention policy, and restart recovery. Do not create a second viewer service or touch the 7860 process.
- Copy/verify the pinned inputs before execution. Recheck their hashes before presenting or accepting a candidate; changed inputs make the job stale and require regeneration.
- Serve artifacts only through a job-ID/filename allowlist after resolving and verifying containment under the candidate root. Never expose arbitrary local paths.
- Keep original GLBs and current candidate previews separate. The browser should compare original and fixed parts/axes, animated models, diagnostic images, and per-joint numeric diffs. Candidate results remain visible after refresh.
- On acceptance, create a new revision directory with candidate Structure, accepted batch record, source pins, validation report, and asset references. Preserve the raw prediction, original Structure, review file, prior candidates, and rejection records unchanged.

## Fixer Package Review and Risks

The supplied `infer-result-fixer` archive contains `fixer_main.py`, `fixer_core.py`, `fixer_context.py`, `fixer_engine.py`, `fixer_render.py`, and `SKILL.md`. Its advertised workflow covers the desired output set, and it uses NumPy plus its own GLB container/accessor reader/writer rather than invoking inference or requiring a GPU. The archive does not include a software license, automated test suite, dependency lock, or the independent `logs/verify.py` script described in the execution notes. The delivery directory has results and a separate verification script, but not the original input files or full fixer package; the sibling project folder and archive together provide additional inputs/source, but are not a self-contained reproducibility bundle.

Do not deploy the archive as-is. Before integration, resolve these review items:

- **License and provenance:** obtain explicit license/ownership confirmation and pin the reviewed archive hash. Do not redistribute or silently copy its code into this repository before this is clear.
- **Unit and frame ambiguity:** the sample's GLB contains node transforms and its GLB world space is meters while Structure is millimeters. Audit every geometry accessor, node transform, animation channel, and Structure orientation conversion. Require an explicit, tested transform contract; never infer a factor of 1000 solely from a coincidental dimension or apply it twice.
- **Correction semantics:** the engine description says pivots are resolved to each child's proximal cap, while its change flag is based on a tolerance. Confirm the returned `pivot_mm` behavior for sub-tolerance changes. Decide and document whether values below tolerance are preserved or snapped; test both. Review bone direction, plane-normal voting/fallback, sign continuity, non-revolute joints, missing geometry, duplicate labels/IDs, disconnected hierarchies, and degenerate/empty meshes.
- **Animation contract:** the builder edits low-level GLB JSON/accessors. Verify multiple primitives, interleaved/normalized accessors, sparse accessors, all node transforms, animation samplers/interpolation, quaternion sign/continuity, non-rotation channels, skins, extensions, materials, and scene roots. The provided independent verifier samples only every fourth key in the sample and should be replaced/extended to inspect every relevant key and decoded world transforms.
- **Independent verification:** the documented independent verifier is not part of the fixer archive and the main CLI's exit code is not a substitute for an independently implemented verifier. Vendor a separately reviewed verifier and run it against the generated bytes, not in-memory fixer records.
- **Evidence and claims:** face conservation and geometric plausibility do not prove semantic segmentation, correct joint type, physical intent, or manufacturability. The UI must distinguish data-integrity checks, geometry heuristics, human statements, and unresolved judgments.
- **Failure safety:** malformed GLB, oversized files, unexpected extensions, timeout, partial output, and concurrent requests must fail closed. Outputs are written to a temporary job directory and become visible only after all required artifacts and manifest are atomically finalized.

## Implementation and Acceptance

Implement the complete candidate path, not a standalone audit-only UI, but gate each stage with tests before enabling it for arbitrary inference folders:

1. Resolve package licensing/provenance; vendor the pinned source only after approval. Add a project-owned adapter around a callable engine API (preferred) or a fixed executable invocation. Keep job orchestration separate from geometry algorithms.
2. Build fixtures from the supplied full run folder plus synthetic fixtures covering transforms, non-mm dimensions, multiple primitives, unsupported animation cases, missing files, and malformed GLBs. Capture expected reports and hashes without modifying the provided source folder.
3. Implement persistent jobs and batch-candidate records with path containment, atomic outputs, cancellation/timeouts, source pinning, and restart recovery.
4. Integrate report, generated asset, and independently verified result endpoints; add UI for job state, full candidate diffs, six-slot original/candidate comparison, reports, and explicit batch accept/reject.
5. Implement the independent verifier and fail candidate readiness if any mandatory invariant fails. A failure may still expose audit evidence, but must not advertise corrected assets as verified.
6. Run offline test suites, then execute the supplied fixture into a fresh AI4D candidate directory. Compare resulting candidate JSON, GLBs and renders with the supplied reference, explain intentional differences, and visually inspect all views and animation. Never use the existing delivery artifacts as a substitute for a fresh run.

Acceptance requires all of the following:

- official run files and 7860 service are unchanged;
- the exact input hashes and coordinate/unit transform are displayed and checked;
- all seven checks have explicit human result, engine result, evidence, and disagreement state;
- each correction has deterministic before/after values, reason, magnitude, and joint identity;
- original and fixed GLBs load; animation preserves intended angle samples and pivot binding; original rest pose is recoverable within documented tolerances;
- an independently implemented verifier passes against generated files, including all relevant animation keys and node transforms;
- the UI restores jobs after page/server restart, distinguishes partial/not-generated/failed/verified assets, and never auto-approves;
- accepted revisions are immutable and reference all source/candidate hashes; raw output equality is tested;
- unsupported or ambiguous inputs produce a clear manual-review result rather than a fabricated pass or partial “success”.

## Current Status

On 2026-11-17 the supplied sample reports five parts/joint structural categories passing and the axis check failing. It proposes moving pivots for `joint_0`, `joint_3`, and `joint_4`, rebuilding the `joint_4` axis, and reports post-build checklist success. The sample output is a useful golden fixture, not yet proof of general correctness. No Web integration, fixer execution, source edit, or service restart is authorized by this design review.