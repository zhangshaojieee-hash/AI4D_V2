from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import gradio as gr

from ai4d.magnetization import generate_candidates
from ai4d.review import load_structure, save_review


DEFAULT_STRUCTURE = Path(
    "/home/duojie/projects/ai4d/baselines/000-default/"
    "a51d8e27b2a9d6efd4037ca9fc59928105bea0736faf3c0197a3e604fff4766c_20261014_134524/"
    "structure.json"
)


def _json_text(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _load_structure(path_value: str | None):
    path = Path(path_value or "").expanduser()
    if not path.is_file():
        raise gr.Error("请输入有效的 Structure JSON 路径。")
    try:
        structure, model_path, output_dir = load_structure(path)
    except (OSError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc
    part_rows = [
        [part.get("id"), part.get("label"), part.get("segmentation_present"), part.get("confidence")]
        for part in structure.get("parts", [])
    ]
    joint_rows = [
        [joint.get("id"), joint.get("type"), joint.get("parent_part"), joint.get("child_part"), joint.get("axis"), joint.get("range_rad")]
        for joint in structure.get("joints", [])
    ]
    return (
        _json_text(structure),
        part_rows,
        joint_rows,
        model_path,
        output_dir,
        f"已加载：{path}",
    )


def _save_review(path_value: str, decision: str, reviewer: str, notes: str, *checks: bool):
    try:
        message, review = save_review(path_value, decision, reviewer, notes, *checks)
    except (OSError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc
    return message, _json_text(review)


def _generate_magnetization(path_value: str):
    try:
        output_path, result = generate_candidates(path_value)
    except (OSError, ValueError, PermissionError) as exc:
        raise gr.Error(str(exc)) from exc
    rows = [
        [
            item["id"],
            item["region_label"],
            item["target_part"],
            item["direction_model"],
            item["strength_normalized"],
            item["approved"],
            item["device_ready"],
        ]
        for item in result["candidates"]
    ]
    return (
        f"已生成 {len(rows)} 个候选：{output_path}",
        rows,
        _json_text(result),
    )


def create_app() -> gr.Blocks:
    with gr.Blocks(title="AI4D Project") as demo:
        gr.Markdown("# AI4D Project\n项目版 Instruct Particulate 增强界面")
        with gr.Tab("结构识别与审核"):
            structure_path = gr.Textbox(
                label="Structure JSON 路径",
                value=str(DEFAULT_STRUCTURE),
                placeholder="/home/duojie/projects/ai4d/.../structure.json",
            )
            load_button = gr.Button("加载结构结果", variant="primary")
            load_status = gr.Markdown()
            model_preview = gr.Model3D(label="部件与关节轴预览", height=420)
            output_dir = gr.Textbox(label="官方输出目录", interactive=False)
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 部件")
                    parts_table = gr.Dataframe(
                        headers=["ID", "名称", "分割存在", "置信度"],
                        datatype=["str", "str", "bool", "number"],
                        interactive=False,
                    )
                with gr.Column():
                    gr.Markdown("### 关节")
                    joints_table = gr.Dataframe(
                        headers=["ID", "类型", "父部件", "子部件", "轴", "范围(rad)"],
                        interactive=False,
                    )
            structure_json = gr.Code(label="Structure JSON", language="json", interactive=False)

            gr.Markdown("### 人工审核")
            with gr.Row():
                parts_correct = gr.Checkbox(label="部件正确")
                segmentation_correct = gr.Checkbox(label="分割正确")
                joint_exists = gr.Checkbox(label="关节存在")
                joint_type_correct = gr.Checkbox(label="关节类型正确")
            with gr.Row():
                parent_child_correct = gr.Checkbox(label="父子关系正确")
                axis_correct = gr.Checkbox(label="轴线正确")
                unit_confirmed = gr.Checkbox(label="单位已确认")
            decision = gr.Radio(
                ["待审核", "需要修正", "通过结构审核"],
                label="审核决定",
                value="待审核",
            )
            reviewer = gr.Textbox(label="审核人")
            notes = gr.Textbox(label="备注", lines=3)
            save_button = gr.Button("保存审核记录")
            review_status = gr.Markdown()
            review_json = gr.Code(label="human_review.json", language="json", interactive=False)

        with gr.Tab("运动规划"):
            gr.Markdown("结构审核通过后，在这里接入 MotionIntent 和运动动画预览。")
            gr.Markdown("当前状态：尚未开放自动运动规划。")
        with gr.Tab("磁化区域"):
            gr.Markdown("这里将展示充磁区域、归一化磁化方向、候选评分和物理检查结果。")
            gr.Markdown("当前材料默认具有柔性，不单独选择柔性区域。")
            magnetization_button = gr.Button("生成充磁候选", variant="primary")
            magnetization_status = gr.Markdown()
            magnetization_table = gr.Dataframe(
                headers=["候选 ID", "区域", "目标部件", "方向", "强度(归一化)", "已批准", "设备可用"],
                interactive=False,
            )
            magnetization_json = gr.Code(label="magnetization_candidates.json", language="json", interactive=False)
        with gr.Tab("安全检查"):
            gr.Markdown("未经人工审核的结果不能进入运动、磁化或设备流程。")

        load_button.click(
            _load_structure,
            inputs=[structure_path],
            outputs=[structure_json, parts_table, joints_table, model_preview, output_dir, load_status],
        )
        save_button.click(
            _save_review,
            inputs=[
                structure_path,
                decision,
                reviewer,
                notes,
                parts_correct,
                segmentation_correct,
                joint_exists,
                joint_type_correct,
                parent_child_correct,
                axis_correct,
                unit_confirmed,
            ],
            outputs=[review_status, review_json],
        )
        magnetization_button.click(
            _generate_magnetization,
            inputs=[structure_path],
            outputs=[magnetization_status, magnetization_table, magnetization_json],
        )
    return demo


def main() -> None:
    port = int(os.environ.get("AI4D_PORT", "7861"))
    create_app().launch(server_name="0.0.0.0", server_port=port)


if __name__ == "__main__":
    main()
