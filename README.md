# AI4D Project Adapter

This directory contains project-owned adapters and schemas for the official
Instruct Particulate Space. The official checkout at `../instruct-particulate`
is treated as a read-only reference.

## Current adapter

`ai4d.adapters.particulate.ParticulateOutputAdapter` parses an official output
folder after inference has completed. It does not invoke the Gradio UI or
modify the official Space. The adapter records the input SHA-256, checkpoint,
raw output directory, and the observed `metadata.json` and `kinematic.json`
formats before producing a project `Structure JSON` candidate.

The official checkpoint currently emits revolute axes as six-value Plucker
coordinates and joint ranges in radians. The adapter preserves those values
under `raw_prediction` and does not reinterpret them as a calibrated device
command.

For revolute joints, `origin_mm` is the closest-to-coordinate-origin point
recovered from the official Plucker pair (`moment × unit_axis`), after inverse
orientation rotation and one unit conversion to millimeters. It is an axis
reference point, not a physically validated joint center. A refit-point
centroid midpoint, when available, is stored only as
`joint_geometry_hint.centroid_midpoint` with its derived source and never
replaces the official-axis reference point. Automatic geometry checks are
reported separately and leave `review.status` as `candidate`; only the human
review workflow can record a review decision.

## Vision relay for auto-kinematic extraction

The official auto-kinematic step uses a vision-language model only to inspect
four Blender renders and return link/joint JSON plus 2D point prompts. The
project wrapper can send the same request through an OpenAI-compatible relay
without changing the official checkout.

Set these variables in the same WSL shell that starts the project UI:

```bash
export AI4D_VISION_BASE_URL="https://relay.example/v1"
export AI4D_VISION_MODEL="your-vision-model"
read -s AI4D_VISION_API_KEY
export AI4D_VISION_API_KEY
export BLENDER_BIN=/usr/bin/blender
```

The default development entry point is the official 7860 UI. Start it from
the read-only/reference checkout (the adapter hook is installed in its
`finish_predict_on_cpu` callback):

```bash
cd /home/duojie/projects/ai4d/instruct-particulate
source /home/duojie/miniforge3/etc/profile.d/conda.sh
conda activate particulate-env
export GRADIO_SERVER_PORT=7860
CUDA_VISIBLE_DEVICES=0 python app.py
```

After official inference finishes, the 7860 UI writes `structure.json` beside
the official output files. Set `AI4D_PROJECT_ROOT` only when the adapter is in
a non-default location. The older `ai4d.official_ui` wrapper and port 7862 are
kept for compatibility, but are not the default development path.

The relay must accept `POST {base_url}/chat/completions` with multimodal
`messages`, `image_url` data URLs, and a JSON object in the assistant message.
The API key is never written to logs or project files. If no relay URL is set,
the wrapper leaves the official provider untouched.

## Example

```bash
PYTHONPATH=. python -m ai4d.adapters.particulate \
  /home/duojie/projects/ai4d/baselines/000-default/<run-directory>
```

The command writes `structure.json` beside the official files unless an output
path is provided. Predictions remain `candidate` and require human review.

## Enhanced UI

The project-owned UI mirrors the official Space's model/result layout and adds
structure review plus placeholders for motion, magnetization, and safety
stages. The project assumes the 4D-printing material is already flexible, so it
does not expose a separate flexible-region selection stage. Start it with:

```bash
cd /home/duojie/projects/ai4d/ai4d-project
PYTHONPATH=. AI4D_PORT=7861 \
  /home/duojie/miniforge3/envs/particulate-env/bin/python -m ai4d.ui_app
```

Open `http://localhost:7861`. The UI writes `human_review.json` beside the
selected `structure.json`; it does not modify the official Space output or
prediction. All seven structure checks must be true before the review status
can become `approved_for_planning`. After that gate, the next planning stage is
magnetization-region and direction candidate generation; flexible-region
selection is intentionally out of scope because the material is treated as
flexible by default. The first candidate generator creates symbolic regions,
axis-perpendicular normalized directions, and normalized strengths only; all
candidates remain unapproved and device-disabled.

Clicking `生成充磁候选` requires `human_review.json` to have status
`approved_for_planning` and all seven structure checks set to `true`. The
result is written as `magnetization_candidates.json`; it is a review artifact,
not a device command.


## Legacy 7862 Wrapper

## End-to-end inference result correction

The target workflow is to turn a human review of a completed inference into a persisted, batch correction candidate with audit evidence, corrected Structure/GLB/animation assets, visual before/after comparison, and independent post-build verification. This is not implemented in the Web workbench yet. Its workflow contract, package review findings, risks, and acceptance criteria are in [`docs/inference-result-correction-workflow.md`](docs/inference-result-correction-workflow.md). The official prediction and source Structure remain immutable; generating or validating a candidate does not approve it.

`ai4d.official_ui` is the project-owned enhanced version of the official
Gradio UI. It imports the read-only `instruct-particulate/app.py`, reuses its
actual `InstructParticulateApp` and `create_gradio_app`, and appends an Adapter
status bar at the bottom. After official inference finishes, it automatically
writes `structure.json` beside that run's official outputs and displays its
path, part count, joint count, and review status.

This wrapper is retained for compatibility only. The normal development path
is the official `app.py` on port `7860` described above.

Run it on port `7862` only when explicitly needed:

```bash
cd /home/duojie/projects/ai4d/ai4d-project
PYTHONPATH=. AI4D_PORT=7862 \\
  /home/duojie/miniforge3/envs/particulate-env/bin/python -m ai4d.official_ui
```

Open `http://localhost:7862`. This wrapper does not edit the official
checkout. Its output root defaults to `ai4d-project/runs/official-ui`; set
`AI4D_OFFICIAL_OUTPUT_ROOT` to change it. The status bar is display-only for
this step: the generated structure remains a candidate and still requires
human review.