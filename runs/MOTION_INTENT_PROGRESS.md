# MotionIntent Progress Log

## 2026-11-17 End-to-end inference result correction design review

### Scope

- Reviewed the user-supplied `infer-result-fixer` source archive and its successful sample outputs without running the fixer or changing inference outputs.
- Added [`docs/inference-result-correction-workflow.md`](../docs/inference-result-correction-workflow.md) as the target contract for a single Web action that creates a persisted batch candidate, audit/fix reports, corrected Structure, annotated and animated GLBs, comparison renders, and independent verification.
- Updated project and Web READMEs to distinguish the target workflow from currently implemented single-joint model suggestions.

### Review findings and boundaries

- The archive contains fixer modules but no software license, dependency lock, automated test suite, or the independent verifier described in its execution notes. Resolve source provenance/license before vendoring or redistribution.
- The sample is a useful golden fixture but does not prove generality. Coordinate/unit conversion, low-level GLB accessor and animation handling, pivot snap semantics, unsupported inputs, and verifier independence need explicit tests.
- The complete path must preserve official raw outputs and the source Structure, persist source hashes and job state, generate outputs only in an AI4D-owned isolated directory, and require identified human accept/reject. Candidate success never approves planning or device execution.
- No fixer was executed; no project source, user output, official 7860 process, or Web service was modified or restarted.

## 2026-11-14 Automatic Instruct-Particulate result capture

### Scope

- Added a loopback-only Web completion endpoint. Instruct-Particulate's official `finish_predict_on_cpu()` callback sends a unique task ID and that inference's exact output directory after the official adapter writes `structure.json`.
- The Web service verifies that the resolved output directory is inside the configured official output root, registers the task, and generates `structure.json` only if missing. The browser polls recent task records and fills the output/Structure paths, then displays the adapter summary without copying a terminal path.
- Added `AI4D_OFFICIAL_OUTPUT_ROOT` and `AI4D_WEB_COMPLETION_URL` deployment settings. The official inference and Web processes must run on the same host and use the same output root; the completion URL default targets Web port 8092.

### Boundaries

- The flow uses the inference completion callback and its output directory; it does not inspect iframe DOM or guess the newest file in a shared directory.
- Official raw predictions are unchanged. Structure remains subject to human review; no candidate is auto-approved and no device command is generated.
- Completion registration is process-memory state with a bounded recent-task list. Notification failure does not fail official inference; the official console path remains available.

### Evidence

- Added tests for task registration, structure generation, status listing, and output-root escape rejection.
- Full project suite: 33 passed. Static diagnostics reported no errors in changed Python, JavaScript, and test files.
- No new inference was run; the installed/running Demo and Web processes were not restarted in this implementation pass.

## 2026-11-14 Offline candidate validation

### Scope

- Added `ai4d.motion_intent.validate_candidate_file()` for JSON syntax and Draft 2020-12 schema validation of StructureCorrection and MotionIntent candidates.
- Added `validate_motion_ranges()` to check each explicit `positions_rad` sample against the selected structure's revolute `range_rad`.
- Added `validate_motion_candidate_files()` to run both checks for a MotionIntent JSON file and its selected Structure JSON.
- The MotionIntent schema now requires non-empty sampled positions per coordinated joint.

### Boundaries

- Validation returns a separate report. It does not mutate the candidate approval, selected Structure JSON, or official raw predictions.
- Range checks reject unknown/duplicate joints, non-revolute joints, invalid or inverted ranges, non-finite values, and out-of-range samples. No range is silently reordered or repaired.
- Passing means only schema and sample-bound checks passed; continuous trajectory, physical feasibility, human approval, and printability are not established.
- `device_ready` and `device_command_generated` remain false. No model API was selected or called.

### Evidence

- `tests/test_motion_intent.py` covers valid schema, invalid JSON/schema, exact-boundary samples, out-of-range samples, invalid joint data, and unchanged candidate approval.
- Verification: `tests/test_motion_intent.py` passed (9 tests); final full project suite passed (26 tests); both JSON Schemas passed Draft 2020-12 self-validation; static diagnostics reported no errors.
- The latest real Structure JSON was rejected by the MotionIntent schema as expected; it is source structure data, not a MotionIntent candidate.

### Remaining

- Complete the deterministic offline MotionIntent builder and immutable candidate persistence.
- Add fixtures derived from actual Structure JSON runs and test correction-version selection.
- Compare visual model APIs only after the offline data path and fixture evaluation are stable.