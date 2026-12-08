from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import gradio as gr

from ai4d.adapters.particulate import ParticulateOutputAdapter
from ai4d.vision_relay import call_auto_kinematics_model_via_relay


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = Path(
    os.environ.get(
        "INSTRUCT_PARTICULATE_ROOT",
        "/home/duojie/projects/ai4d/instruct-particulate",
    )
).expanduser().resolve()
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs" / "official-ui"

if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

import app as official_app  # noqa: E402


_ADAPTER_STATUS: dict[str, Any] = {
    "state": "waiting",
    "message": "等待官方推理完成。",
    "path": None,
}


def _run_adapter_after_inference(result: Any) -> Any:
    """Keep the official return values while creating project Structure JSON."""
    global _ADAPTER_STATUS
    try:
        output_dir = Path(str(result[2])).expanduser().resolve()
        structure_path = ParticulateOutputAdapter().write(output_dir)
    except (IndexError, TypeError, OSError, ValueError) as exc:
        _ADAPTER_STATUS = {
            "state": "error",
            "message": f"Adapter 未能生成 structure.json：{exc}",
            "path": None,
        }
        print(_ADAPTER_STATUS["message"])
        return result

    _ADAPTER_STATUS = {
        "state": "ready",
        "message": "已生成 structure.json。",
        "path": str(structure_path),
    }
    print(f"Adapter wrote {structure_path}")
    return result


def _latest_structure_path(output_root: Path) -> Path | None:
    candidates = [path for path in output_root.rglob("structure.json") if path.is_file()]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def adapter_status_markdown(output_root: str | Path) -> str:
    """Return the bottom-bar status for the latest adapter output."""
    status = dict(_ADAPTER_STATUS)
    latest_path = _latest_structure_path(Path(output_root).expanduser().resolve())
    if latest_path is not None and status.get("state") != "error":
        try:
            structure = json.loads(latest_path.read_text(encoding="utf-8"))
            parts = len(structure.get("parts", []))
            joints = len(structure.get("joints", []))
            return (
                "### Adapter 状态：✅ 已生成 `structure.json`\n"
                f"路径：`{latest_path}`\n\n"
                f"部件：`{parts}`　关节：`{joints}`　审核状态：`{structure.get('review', {}).get('status', 'unknown')}`"
            )
        except (OSError, ValueError, TypeError) as exc:
            status = {
                "state": "error",
                "message": f"structure.json 无法读取：{exc}",
                "path": str(latest_path),
            }

    if status.get("state") == "error":
        return f"### Adapter 状态：❌ {status['message']}"
    return "### Adapter 状态：⏳ 等待官方推理完成，生成 `structure.json`。"


def create_app() -> tuple[gr.Blocks, Path]:
    output_root = Path(
        os.environ.get("AI4D_OFFICIAL_OUTPUT_ROOT", str(DEFAULT_OUTPUT_ROOT))
    ).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    official_app.finish_predict_on_cpu = _run_adapter_after_inference
    if os.environ.get("AI4D_VISION_BASE_URL") or os.environ.get("OPENAI_BASE_URL"):
        official_app.call_auto_kinematics_model = call_auto_kinematics_model_via_relay
        print("AI4D vision relay enabled for auto-kinematic extraction")
    model_app = official_app.InstructParticulateApp(output_root=output_root)
    demo = official_app.create_gradio_app(model_app)

    with demo:
        gr.Markdown(
            "---\n## AI4D Adapter\n"
            "官方推理完成后，项目 adapter 会自动生成统一的 `structure.json`。",
            elem_classes=["ai4d-adapter-status"],
        )
        adapter_status = gr.Markdown(
            adapter_status_markdown(output_root),
            elem_classes=["ai4d-adapter-status"],
        )
        status_timer = gr.Timer(value=2.0)
        status_timer.tick(
            fn=lambda: adapter_status_markdown(output_root),
            inputs=None,
            outputs=adapter_status,
            queue=False,
        )

    return demo, output_root


def main() -> None:
    port = int(os.environ.get("AI4D_PORT", "7862"))
    share = os.environ.get("GRADIO_SHARE", "0").lower() in {"1", "true", "yes"}
    demo, output_root = create_app()
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=share,
        ssr_mode=False,
        allowed_paths=[str(output_root), str((OFFICIAL_ROOT / "examples").resolve())],
    )


if __name__ == "__main__":
    main()
