# AI4D 扁平化仿生 4D 打印与上位机重构：阶段 0–3 垂直切片工程开发规范

> **适用仓库**：`https://github.com/zhangshaojieee-hash/-particulate-.git`（AI4D Project Adapter）
>
> **硬件目标**：Voron Tridex（IDEX 独立双喷头：`T0` 硬磁 TPU + ≥60 匝 ±Z 轴随动充磁线圈；`T1` 软磁/柔性 TPU）+ Klipper / Moonraker / Fluidd
>
> **编写日期**：2026-12-15
>
> **开发策略**：采用“先搭 Web 2.0 干净骨架，再按阶段逐屏点亮”的垂直切片顺序，确保每完成一个阶段都能在浏览器里直接看到交互效果，避免前端返工。

## 0. 全局架构与工程红线

### 0.1 双模式融合架构与 AI 职责边界

系统升级为**双入口、统一制造下游**的架构：

1. **主力入口 — AI 扁平化仿生 4D 生成模式（`planar_biomimetic_2_5d`）**：针对 FDM 磁性 TPU 与 ±Z 随动线圈的物理优势区（2.5D 变厚度薄壳 + 柔性铰链），由 AI 根据自然语言需求生成结构化 `planar_design.json`，再经由确定性后端编译器生成水密 STL 与标准 `magnetization_field.json`。

2. **兼容入口 — 通用 3D 铰接导入模式（`Instruct-Particulate`）**：完整保留现有的 `ai4d/adapters/particulate.py`、`structure.json`、`human_review.json` 与 `/api/inference/complete` 回调链路，收敛至工作区 4，不干扰主流程。

3. **严格 AI 职责边界**：AI **严禁直接输出 G 代码或原始三角面片**，仅允许输出受 JSON Schema 约束的 2.5D 几何原语与充磁分区定义；所有几何校验、拉伸建模、PrusaSlicer 切片、路径打断插值、时空补偿、宏注入与安全拦截均由确定性 Python 程序完成。

### 0.2 全局不可破坏的工程红线

* **原始文件只读**：Instruct-Particulate 原始输出、原始 `structure.json` 以及每次生成的 `planar_design.json` 均采用版本化/独立任务目录存储（如 `runs/<job_id>/`），不得静默覆写历史版本。

* **物理与电气硬约束**：

  * 磁化方向严格锁定 `constraint_mode: "z_axis_only"`，极性仅允许 `{-1, 0, 1}`。

  * `T1` 喷头区域强制 `polarity = 0`，切片注入阶段完全跳过 `T1` 挤出段。

  * 下发打印或点动测试必须通过 `AI4D_ENABLE_DEVICE_CONTROL=1` 环境变量门控 + 安全限值终检。

  * **急停特权通道**：一键软件急停（`M112` + `MAG_ESTOP`）**不受** `AI4D_ENABLE_DEVICE_CONTROL` 限制，任何状态下点击都必须立即执行。

* **测试零回归**：每个阶段完成后必须运行 `pytest`，确保原有 `tests/` 与新增单测全部通过。

* **坐标系约定**：统一采用右手坐标系 `+Z` 向上（`model_local_right_handed_z_up`），局部原点 `(0, 0, 0)` 位于模型底面几何中心，经 `bed_transform` 平移至热床中心 `bed_center_xy_mm`。

### 0.3 垂直切片开发总览与目录增量

| 阶段 | 核心目标 | 涉及主要文件 | 
| ----- | ----- | ----- | 
| **阶段 0** | 搭好 Web 2.0 轻量深色工业风骨架，接通 Fluidd/Moonraker 急停与旧 3D 链路 | `web/static/`（全面重构）、`web/app.py`（Moonraker 基础代理）、`tests/test_web_moonraker.py` | 
| **阶段 1** | 落地数据契约与编译器，点亮**工作区 1**的蝴蝶 3D 预览与参数微调 | `ai4d/schemas/planar_design.schema.json`、`ai4d/schemas/magnetization_field.schema.json`、`ai4d/planar_compiler.py`、`examples/butterfly_50x30.planar_design.json`、`web/static/js/viewport_3d.js`、`tests/test_planar_compiler.py` | 
| **阶段 2** | 接入 AI 扁平化建模器与自修复闭环，点亮**工作区 1**的自然语言生成 | `ai4d/planar_generator.py`、`examples/`（抓手/尺蠖预设）、`web/app.py`（`/api/planar/generate`）、`tests/test_planar_generator.py` | 
| **阶段 3** | 落地切片与磁控宏注入，点亮**工作区 2**轨迹仿真与**工作区 3**一键下发打印 | `ai4d/slicer.py`、`ai4d/gcode_injector.py`、`docs/klipper-magnet-macros.cfg`、`web/static/js/gcode_viewer.js`、`tests/test_gcode_injector.py` | 

## 1. 阶段 0：Web 2.0 轻量深色工业风骨架、Fluidd/Moonraker 接入与旧链路迁移

### 1.1 任务目标

优先彻底重构杂乱的旧 `web/` 界面，打造**轻量深色工业风（Lightweight Dark Industrial）、单屏四工作区**的新上位机框架（默认端口 `8092`）。先让**工作区 3（Fluidd 内嵌 + Moonraker 状态监控与 `M112` 急停）**和**工作区 4（历史任务与原有 `Instruct-Particulate` 3D 导入）**立即可用，为工作区 1、2 预留标准三栏骨架与 Three.js 画布容器。

### 1.2 前端设计系统（轻量深色工业风，低内存高帧率）与目录拆分（`web/static/`）

* **性能硬约束（零 GPU 合成开销）**：**严禁使用 `backdrop-filter`、`filter: blur(...)` 及全屏环境光斑图层**，避免与 Three.js WebGL 画布及 Fluidd iframe 叠加导致浏览器显存/内存暴涨；全部采用实心扁平深色材质与 `1px` 精细分割线，保证低配电脑长时间运行稳定流畅。

* **配色规范（工业暗色主题）**：主底色 `#0B0F17`、面板底色 `#111827`、次级卡片/输入框 `#161E2E`、细边框 `#1F2937`（悬停/激活 `#334155`）、主文字 `#F3F4F6`、次级文字 `#9CA3AF`、强调蓝 `#3B82F6`、`+Z` 充磁青蓝 `#06B6D4`、`-Z` 充磁玫红 `#F43F5E`、无磁/柔性灰 `#64748B`、一键急停实心警示红 `#DC2626`。

* **单屏固定视口**：根容器锁定 `100vh`（左右侧栏采用标准 Flex/Grid 并排布局，不悬浮覆盖 3D 画布，内部独立细滚动条），避免整页拉长；采用模块化原生 ES6 JS + Tailwind CSS + Three.js ES Module，零 Node 打包门槛。

* **文件拆分**：

  * `web/static/index.html`：单屏骨架（52px 顶部全局栏 + 4 个视图容器）

  * `web/static/css/workbench.css`：设计变量、滑块与滚动条工业样式

  * `web/static/js/state.js`：前端全局状态（当前模式、当前 `job_id`、设计草稿、Moonraker 配置）

  * `web/static/js/api.js`：统一 `fetch` 封装与错误 Toast 提示

  * `web/static/js/moonraker_panel.js`：顶栏温度/急停状态轮询 + 工作区 3 的 Fluidd iframe 与连接配置

  * `web/static/js/legacy_3d.js`：工作区 4 的历史任务列表与原有 `Instruct-Particulate` 3D 回调、诊断及七项审核表单

  * `web/static/js/viewport_3d.js` & `web/static/js/gcode_viewer.js`：阶段 0 先建占位初始化脚本，分别在阶段 1 和阶段 3 点亮

### 1.3 页面布局明细

1. **顶部全局栏（52px，常驻）**：

   * 左：AI4D Logo + 模式切换胶囊（`扁平化仿生 4D` / `通用 3D 导入`）。

   * 中：4 步流程 Tab（`1. AI 建模分区`、`2. 切片与磁控仿真`、`3. 打印机与 Fluidd`、`4. 历史任务`）。

   * 右：Moonraker 状态灯（显示 `T0 / Bed` 实时温度，点击弹出 IP 配置弹窗）+ 醒目红色 **`急停 M112`** 按钮。

2. **工作区 1 — AI 建模与分区台（左 320px / 中自适应 / 右 300px）**：阶段 0 完成三栏空壳与参数控件占位，阶段 1/2 接通数据。

3. **工作区 2 — 切片与磁控仿真（左 320px / 中自适应 / 右 300px）**：阶段 0 完成三栏空壳与时空补偿滑块占位，阶段 3 接通数据。

4. **工作区 3 — 打印机与 Fluidd 控制台（左自适应 / 右 340px，阶段 0 即刻可用）**：

   * 左栏：全高度 `<iframe>` 嵌入 Voron Tridex 的 **Fluidd** 界面（顶角附带“刷新”和“新窗口打开 Fluidd”按钮，防止浏览器拦截时无法操作）。

   * 右栏：Moonraker 连接设置卡片、实时状态与温度监控、充磁线圈安全点动测试区（`+Z 测试` / `-Z 测试` / `立即关闭`）、G 代码下发占位卡（阶段 3 启用）及急停事件日志。

5. **工作区 4 — 历史任务与通用 3D 导入（阶段 0 即刻可用）**：

   * 左侧展示 `runs/` 历史任务列表；右侧完整承接原有 `Instruct-Particulate` 回调监听、`structure.json` 诊断与 `human_review.json` 七项审核表单，确保旧功能零丢失。

### 1.4 后端基础路由（`web/app.py` 阶段 0 增量）

| 路由 | 方法 | 功能与安全门控说明 | 
| ----- | ----- | ----- | 
| `/api/moonraker/config` | `GET/POST` | 读取/保存打印机上位机 Moonraker URL（如 `http://192.168.1.50:7125`）与 Fluidd URL（如 `http://192.168.1.50`） | 
| `/api/moonraker/status` | `GET` | 代理查询 Moonraker `/printer/objects/query?extruder&heater_bed&print_stats&webhooks`，返回在线状态、温度、进度及 `device_control_enabled` 标志 | 
| `/api/moonraker/magnet-test` | `POST` | **受 `AI4D_ENABLE_DEVICE_CONTROL=1` 门控**：发送受安全限幅的 `MAG_SET`/`MAG_OFF` 到 `/printer/gcode/script` 进行线圈点动联调 | 
| `/api/moonraker/estop` | `POST` | **无视门控始终放行**：先尝试发送 `MAG_ESTOP` 拉低磁控引脚，同时立即调用 Moonraker `POST /printer/emergency_stop` 触发 `M112` | 

### 1.5 Fluidd 内嵌与 Moonraker 跨域配置提示

在 Voron Tridex 上位机（Orange Pi 4 Pro）的 `moonraker.conf` 中添加：

```
[authorization]
cors_domains:
  http://localhost:8092
  http://127.0.0.1:8092
  *.local


```

若 Fluidd 所在 Nginx 默认返回 `X-Frame-Options: SAMEORIGIN` 导致 iframe 空白，可在上位机 Nginx 的 Fluidd 站点配置中注释该响应头，或直接使用工作区 3 右上角的“新窗口打开 Fluidd”并列操作。

### 1.6 阶段 0 验收标准

* `tests/test_web_moonraker.py` 覆盖：未开启 `AI4D_ENABLE_DEVICE_CONTROL=1` 时 `/api/moonraker/magnet-test` 返回 `403`；无论门控是否开启，`/api/moonraker/estop` 均放行并依次触发 `MAG_ESTOP` 与 `/printer/emergency_stop`。

* 浏览器打开 `http://localhost:8092`，1440×900 及以上分辨率下无横向滚动条、无杂乱长页堆叠，工作区 3 可正常内嵌/打开 Fluidd 与查询状态，工作区 4 原有 3D 导入与审核链路正常工作。

## 2. 阶段 1：数据契约、确定性编译器与点亮工作区 1（3D 预览与微调）

### 2.1 任务目标

建立 `planar_design.json` 与 `magnetization_field.json` 两份正式 Schema，实现确定性编译器 `ai4d/planar_compiler.py`，接入工作区 1 的 Three.js 视口与右侧属性编辑器，实现**加载蝴蝶预设 → 3D 变厚度与极性着色预览 → 手动微调厚度/喷头/极性并一键重编译水密 STL**。

### 2.2 依赖新增

在 `requirements.txt` / `pyproject.toml` 中确认包含：

* `shapely>=2.0`（2D 多边形布尔运算、连通性与合法性校验）

* `trimesh>=4.0`（2D 多边形拉伸为水密 3D 网格及 STL/GLB 导出）

* `mapbox-earcut` 或 `triangle`（供 `trimesh.creation.extrude_polygon` 进行三角剖分）

* `jsonschema>=4.20`（Draft 2020-12 Schema 校验）

### 2.3 `ai4d/schemas/planar_design.schema.json` 规范定义

```
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://ai4d.local/schemas/planar_design.schema.json",
  "title": "AI4D Planar Biomimetic 2.5D Design",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "mode",
    "design_id",
    "semantic",
    "print_constraints",
    "actuation_modes",
    "regions",
    "safety_limits"
  ],
  "properties": {
    "schema_version": { "type": "string", "const": "1.0" },
    "mode": { "type": "string", "const": "planar_biomimetic_2_5d" },
    "design_id": { "type": "string", "pattern": "^[a-zA-Z0-9_-]{3,64}$" },
    "semantic": {
      "type": "object",
      "additionalProperties": false,
      "required": ["name", "description"],
      "properties": {
        "name": { "type": "string", "minLength": 1, "maxLength": 80 },
        "description": { "type": "string", "minLength": 1, "maxLength": 500 },
        "symmetry": { "type": "string", "enum": ["none", "mirror_x", "mirror_y", "radial"] }
      }
    },
    "print_constraints": {
      "type": "object",
      "additionalProperties": false,
      "required": ["footprint_mm", "layer_height_mm", "nozzle_mm", "bed_center_xy_mm"],
      "properties": {
        "footprint_mm": {
          "type": "array",
          "items": { "type": "number", "exclusiveMinimum": 0, "maximum": 300 },
          "minItems": 2,
          "maxItems": 2
        },
        "layer_height_mm": { "type": "number", "minimum": 0.1, "maximum": 0.6 },
        "nozzle_mm": { "type": "number", "minimum": 0.2, "maximum": 1.2 },
        "min_wall_mm": { "type": "number", "minimum": 0.4, "default": 1.2 },
        "min_overlap_mm": { "type": "number", "minimum": 0.2, "default": 0.4 },
        "bed_center_xy_mm": {
          "type": "array",
          "items": { "type": "number", "minimum": 0, "maximum": 500 },
          "minItems": 2,
          "maxItems": 2
        }
      }
    },
    "actuation_modes": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["mode_id", "external_field_axis", "field_type", "expected_motion"],
        "properties": {
          "mode_id": { "type": "string", "pattern": "^[a-zA-Z0-9_-]+$" },
          "external_field_axis": {
            "type": "array",
            "items": { "type": "number" },
            "minItems": 3,
            "maxItems": 3
          },
          "field_type": {
            "type": "string",
            "enum": ["uniform_static", "alternating_uniform", "rotating", "gradient"]
          },
          "field_strength_mt": { "type": "number", "minimum": 0, "maximum": 500 },
          "expected_motion": { "type": "string", "minLength": 1 }
        }
      }
    },
    "regions": {
      "type": "array",
      "minItems": 1,
      "maxItems": 64,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["id", "role", "extruder", "z_base_mm", "thickness_mm", "geometry_2d", "magnetization"],
        "properties": {
          "id": { "type": "string", "pattern": "^[a-zA-Z0-9_-]{1,48}$" },
          "role": {
            "type": "string",
            "enum": ["fixed_base", "flexure_hinge", "actuated_segment", "passive_frame"]
          },
          "extruder": { "type": "string", "enum": ["T0", "T1"] },
          "mirror_x": { "type": "boolean", "default": false },
          "mirror_y": { "type": "boolean", "default": false },
          "mirror_polarity_mode": {
            "type": "string",
            "enum": ["same", "invert"],
            "default": "same"
          },
          "z_base_mm": { "type": "number", "minimum": 0, "maximum": 20 },
          "thickness_mm": { "type": "number", "minimum": 0.2, "maximum": 10 },
          "geometry_2d": {
            "oneOf": [
              {
                "type": "object",
                "additionalProperties": false,
                "required": ["type", "points_mm"],
                "properties": {
                  "type": { "const": "polygon" },
                  "points_mm": {
                    "type": "array",
                    "minItems": 3,
                    "items": {
                      "type": "array",
                      "items": { "type": "number" },
                      "minItems": 2,
                      "maxItems": 2
                    }
                  }
                }
              },
              {
                "type": "object",
                "additionalProperties": false,
                "required": ["type", "center_mm", "size_mm"],
                "properties": {
                  "type": { "const": "rounded_rect" },
                  "center_mm": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                  "size_mm": { "type": "array", "items": { "type": "number", "exclusiveMinimum": 0 }, "minItems": 2, "maxItems": 2 },
                  "radius_mm": { "type": "number", "minimum": 0, "default": 0 },
                  "rotation_deg": { "type": "number", "default": 0 }
                }
              },
              {
                "type": "object",
                "additionalProperties": false,
                "required": ["type", "center_mm", "radii_mm"],
                "properties": {
                  "type": { "const": "ellipse" },
                  "center_mm": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                  "radii_mm": { "type": "array", "items": { "type": "number", "exclusiveMinimum": 0 }, "minItems": 2, "maxItems": 2 },
                  "rotation_deg": { "type": "number", "default": 0 }
                }
              },
              {
                "type": "object",
                "additionalProperties": false,
                "required": ["type", "start_mm", "end_mm", "width_mm"],
                "properties": {
                  "type": { "const": "capsule" },
                  "start_mm": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                  "end_mm": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                  "width_mm": { "type": "number", "exclusiveMinimum": 0 }
                }
              }
            ]
          },
          "magnetization": {
            "type": "object",
            "additionalProperties": false,
            "required": ["constraint_mode", "polarity", "intensity", "pulse_ms"],
            "properties": {
              "constraint_mode": { "type": "string", "const": "z_axis_only" },
              "polarity": { "type": "integer", "enum": [-1, 0, 1] },
              "intensity": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
              "pulse_ms": { "type": "integer", "minimum": 0, "maximum": 200 },
              "active_layers": {
                "oneOf": [
                  { "type": "string", "const": "all" },
                  { "type": "array", "items": { "type": "integer", "minimum": 1 }, "minItems": 1 }
                ],
                "default": "all"
              }
            }
          }
        }
      }
    },
    "safety_limits": {
      "type": "object",
      "additionalProperties": false,
      "required": ["max_intensity", "max_pulse_ms", "max_duty_cycle"],
      "properties": {
        "max_intensity": { "type": "number", "exclusiveMinimum": 0, "maximum": 1.0 },
        "max_pulse_ms": { "type": "integer", "minimum": 1, "maximum": 150 },
        "max_duty_cycle": { "type": "number", "exclusiveMinimum": 0, "maximum": 0.5 }
      }
    }
  }
}


```

### 2.4 `ai4d/planar_compiler.py` 接口与校验逻辑

核心函数签名：

* `validate_planar_design(design: dict) -> ValidationReport`

* `compile_planar_design(design: dict, output_dir: Path) -> CompilationResult`

确定性检查与编译顺序（任一硬校验失败均抛出 `PlanarValidationError` 并返回结构化错误列表）：

1. **Schema 校验**：使用 `Draft202012Validator` 校验所有字段。

2. **对称展开**：若 `mirror_x == True`，自动克隆区域并将所有顶点 X 坐标取反生成 `<id>_mirror_x`；若 `mirror_polarity_mode == "invert"`，克隆体 `polarity = -polarity`。

3. **几何原语转 `shapely.Polygon`**：`polygon` 检查 `poly.is_valid`（禁止自相交与零面积）；`rounded_rect` / `ellipse` / `capsule` 按 24–32 段圆弧离散化为闭合多边形。

4. **工艺与物理硬校验**：

   * **层高整数倍校验**：`z_base_mm` 与 `thickness_mm` 必须为 `layer_height_mm` 整数倍（容差 `1e-4`）。

   * **包围盒校验**：展开后整体 XY 尺寸不得超过 `footprint_mm` 的 110%。

   * **整体连通性校验**：对所有区域 2D 多边形执行 `shapely.ops.unary_union`，结果必须为单个连通 `Polygon`（出现 `MultiPolygon` 说明存在孤岛断连，报错并列出未连通区域 `id`）。

   * **喷头与磁化一致性校验**：`extruder == "T1"` 时 `polarity` 必须为 `0`；`polarity == 0` 时 `intensity == 0` 且 `pulse_ms == 0`。

   * **安全限值校验**：`intensity <= safety_limits.max_intensity` 且 `pulse_ms <= safety_limits.max_pulse_ms`。

5. **水密 STL 与预览数据导出**：

   * 按 `T0` / `T1` 分组，同喷头相同 `z_base_mm` 与 `thickness_mm` 的重叠区域先做 2D `unary_union`，调用 `trimesh.creation.extrude_polygon(poly, height=thickness_mm)` 并沿 Z 平移 `z_base_mm`，导出 `part_T0.stl`（必选）与 `part_T1.stl`（若存在），校验 `mesh.is_watertight`。

   * 同步导出 `preview_regions.json`（含展开后 2D 轮廓、厚度、喷头与极性）供工作区 1 的 Three.js 视口直接渲染。

6. **编译输出 `magnetization_field.json`**：严格符合 `ai4d/schemas/magnetization_field.schema.json`，包含 `source_design_sha256`、`constraint_mode: "z_axis_only"`、`bed_transform`、仅限 `T0` 且 `polarity != 0` 的展开区域列表、默认 `compensation` 及 `safety_limits`。

### 2.5 点亮工作区 1（后端 API + 前端 Three.js 联调）

* 在 `web/app.py` 新增 `/api/planar/presets`（加载 `examples/` 下预设）和 `/api/planar/compile`（接收 `planar_design.json` 调用 `compile_planar_design` 返回 `job_id` 与 `preview_regions.json`）。

* 在 `web/static/js/viewport_3d.js` 实现基于 `preview_regions.json` 的 Three.js 2.5D 拉伸渲染：按 `+Z`（青蓝）、`-Z`（玫红）、`0`（灰）着色；支持鼠标点击高亮区域，在右侧栏修改厚度、喷头、极性、幅值/脉宽后实时触发 `/api/planar/compile` 刷新 3D 视口与校验诊断灯。

### 2.6 阶段 1 验收标准

* `examples/butterfly_50x30.planar_design.json` 通过 `compile_planar_design` 输出水密 `part_T0.stl`、`part_T1.stl` 与合法 `magnetization_field.json`。

* `tests/test_planar_compiler.py` 至少覆盖 7 个用例：蝴蝶正常编译、水密性检查、镜像极性同向/反向展开、孤岛断连拦截、层高非整数倍拦截、`T1` 误设磁化拦截、超安全脉宽拦截。

* 在 Web 工作区 1 点击蝴蝶预设可立刻看到 3D 变厚度彩色模型，点击翅膀反转极性后模型颜色实时变化且校验通过。

## 3. 阶段 2：AI 扁平化仿生建模器与自修复闭环（点亮工作区 1 自然语言生成）

### 3.1 任务目标

实现 `ai4d/planar_generator.py`，接入兼容 OpenAI 协议的大模型接口，通过“结构化 Prompt + 确定性编译器校验 + 自动错误回传修复”闭环，点亮工作区 1 左侧的自然语言输入框，实现“输入一句话 → 自动生成并渲染合法的扁平化 4D 模型”。

### 3.2 模块接口与内置预设库

* 扩充 `examples/` 下的 3 套零 Token 验证预设：

  1. `butterfly_50x30.planar_design.json`：振翅蝴蝶（50×30 mm，躯干 1.2 mm、铰链 0.6 mm、双翼 0.9 mm、`+Z` 同向极性）

  2. `gripper_4petal_40x40.planar_design.json`：四瓣磁驱抓手（40×40 mm，中心基座 1.2 mm、4 处柔性铰链 0.6 mm、4 片花瓣 0.9 mm）

  3. `inchworm_60x15.planar_design.json`：仿生尺蠖爬行器（60×15 mm，前/中/后三段变极性 `+Z / 0 / -Z` 与两处薄铰链）

* `generate_planar_design(user_prompt: str, constraints: dict | None = None, max_retries: int = 2) -> GenerationResult`

### 3.3 System Prompt 核心工程约束

1. **输出格式**：只输出纯 JSON（严格匹配 `planar_design.schema.json`），禁止输出解释性废话，严禁输出 G 代码。

2. **物理厚度经验规则**：默认层高 `0.3 mm`、喷嘴 `0.6 mm`；所有 `thickness_mm` 与 `z_base_mm` 必须为层高整数倍；柔性铰链推荐 `0.6 mm`（2 层），驱动段推荐 `0.9 mm`（3 层），固定基座推荐 `1.2 mm`（4 层）。

3. **几何防断连规则**：相邻部件在 2D 平面上**必须有 `0.6–1.0 mm` 的重合搭接区**。

4. **对称性优先**：对称结构只定义 `x >= 0` 的右半侧区域并设置 `"mirror_x": true`。

5. **±Z 驱动力矩匹配**：`external_field_axis` 必须与 `±Z` 剩磁正交（如 `[0, 1, 0]` 或 `[1, 0, 0]`），由 $\vec{\tau} = \vec{m} \times \vec{B}$ 产生有效弯曲力矩。

### 3.4 校验-自修复闭环与前端接入

1. LLM 生成初始 JSON → 解析并调用 `validate_planar_design(design)`。

2. 校验失败且 `attempt < max_retries` 时，将具体错误列表作为新一轮 `user` 消息回传给模型要求定向修复；仍失败时返回 `status="needs_manual_fix"`、草稿与错误列表，前端在工作区 1 右侧高亮报错项供人工微调。

3. 在 `web/app.py` 新增 `POST /api/planar/generate`，接通工作区 1 左侧自然语言表单；生成成功后自动调用编译并刷新 Three.js 视口。

### 3.5 阶段 2 验收标准

* `tests/test_planar_generator.py` 使用 Mock LLM 验证：一次通过、首次断连触发第 2 次自修复成功、超重试次数返回结构化诊断、3 个内置预设全部 100% 编译通过。

## 4. 阶段 3：PrusaSlicer CLI、G 代码后处理注入与全链路联调（点亮工作区 2 & 3 下发）

### 4.1 任务目标

实现 `ai4d/slicer.py`、`ai4d/gcode_injector.py` 与 `docs/klipper-magnet-macros.cfg`，点亮**工作区 2**的切片、时空补偿滑块、逐层 3D 轨迹着色仿真与**工作区 3**的一键安全下发打印，完成全链路闭环。

### 4.2 `ai4d/slicer.py` 切片封装规范

* **可执行文件发现**：优先读取环境变量 `PRUSASLICER_BIN`，其次探测 `PATH` 中的 `prusa-slicer`、`PrusaSlicer-console` 及常见安装路径；未找到时抛出带安装指引的 `SlicerNotFoundError`。

* **核心接口**：`slice_stl_to_gcode(stl_t0: Path, stl_t1: Path | None, profile: SliceProfile, output_gcode: Path) -> SliceResult`

* **强制 CLI 约束参数**：禁用圆弧插值（`--gcode-arcs=0`，全输出 `G1` 无 `G2`/`G3`）；强制绝对 XYZ（`G90`）与明确挤出模式（`--use-relative-e-distances=0`）；传 `--center <bed_x>,<bed_y>` 与 `bed_transform` 严格对齐；当 `stl_t1` 存在时按 IDEX 双喷头合并切片。

### 4.3 `ai4d/gcode_injector.py` 后处理算法规范

核心接口：`inject_magnetization(input_gcode: Path, mag_field: dict, output_gcode: Path, compensation: dict | None = None) -> InjectionResult`

1. **G 代码状态机解析**：跟踪 `active_extruder`（`T0`/`T1`）、`abs_xyz`（`G90`/`G91`）、`abs_e`（`M82`/`M83`、`G92 E`）、`(x, y, z, e, f)` 与 `current_layer_idx`。

2. **`T0` 空间求交打断与线性插值**：

   * 将 `magnetization_field.json` 中每个 `T0` 分区的 `polygon_xy_mm` 按 `bed_transform` 变换至热床坐标系。

   * 仅对 `active_extruder == "T0"` 且 $\Delta E > 10^{-6}$ 的 `G1` 挤出线段求交，按交点参数 $0 = t_0 < t_1 < \dots < t_m = 1$ 拆分，取中点判定归属状态，合并相邻同态子段，并线性插值输出：

     $$
     X(t) = x_0 + t(x_1 - x_0),\quad Y(t) = y_0 + t(y_1 - y_0),\quad E(t) = e_0 + t \cdot \Delta E
     $$

     严格保证总挤出量守恒（$\sum \Delta E_i = \Delta E$，误差 $< 10^{-5}$）。

   * 任何空移（`G0` 或 $\Delta E \le 0$）、换头（`T0→T1`）、换层回抽或程序结尾前，若磁控开启则强制注入 `MAG_OFF`。

3. **时空对齐补偿**：定义等效路径补偿弧长：

   $$
   \Delta s = \text{spatial\_offset\_mm} + \frac{F}{60} \cdot \frac{\text{temporal\_offset\_ms}}{1000}
   $$

   在每层连续 `T0` 挤出折线上按累计弧长将磁化切换点前移（$\Delta s > 0$）或后移（$\Delta s < 0$），钳位在当前连续挤出段 $[0, S_{\text{total}}]$ 内。

4. **Klipper 宏注入与导出前安全终检**：

   * 仅在状态变化时插入 `MAG_SET POLARITY=<1|-1> LEVEL=<0.00~1.00> PULSE_MS=<int>` 或 `MAG_OFF`。

   * 扫描最终 G 代码统计 `max_level`、`max_pulse_ms` 及滑动 10 秒窗口最大占空比 `peak_duty_cycle`，超 `safety_limits` 则抛出 `SafetyLimitExceededError` 拒绝导出。

   * 同步输出 `gcode_preview.json`（按层记录起终点、`extruder`、`polarity`、`intensity` 与宏触发点）。

### 4.4 `docs/klipper-magnet-macros.cfg` 固件宏参考配置

```
# Voron Tridex 随动充磁线圈 Klipper 逻辑控制配置（功率级脉宽限幅由外部独立硬件板完成）
[output_pin mag_enable]
pin: PA1                  # 替换为实际主板空闲引脚
value: 0
shutdown_value: 0         # M112 急停或 Klipper 断连时硬件强制拉低

[output_pin mag_dir]
pin: PA2                  # 极性控制引脚：1 表示 +Z，0 表示 -Z
value: 0
shutdown_value: 0

[output_pin mag_level]
pin: PA3                  # PWM 挡位/电流基准引脚（0.0 ~ 1.0）
pwm: True
cycle_time: 0.001
value: 0
shutdown_value: 0

[gcode_macro MAG_SET]
description: 设置随动充磁线圈极性与幅值（仅逻辑触发，硬件端执行脉宽限幅）
gcode:
  {% set polarity = params.POLARITY|default(0)|int %}
  {% set level = params.LEVEL|default(0.0)|float %}
  {% set pulse_ms = params.PULSE_MS|default(0)|int %}
  {% if polarity == 0 or level <= 0.0 %}
    MAG_OFF
  {% else %}
    {% if level > 1.0 %}
      { action_raise_error("MAG_SET: LEVEL exceeds 1.0 safety limit") }
    {% endif %}
    {% if pulse_ms > 150 %}
      { action_raise_error("MAG_SET: PULSE_MS exceeds 150ms safety limit") }
    {% endif %}
    SET_PIN PIN=mag_dir VALUE={ 1 if polarity > 0 else 0 }
    SET_PIN PIN=mag_level VALUE={ "%.3f"|format(level) }
    SET_PIN PIN=mag_enable VALUE=1
  {% endif %}

[gcode_macro MAG_OFF]
description: 关闭充磁线圈输出
gcode:
  SET_PIN PIN=mag_enable VALUE=0
  SET_PIN PIN=mag_level VALUE=0

[gcode_macro MAG_ESTOP]
description: 紧急关闭所有磁控引脚
gcode:
  SET_PIN PIN=mag_enable VALUE=0
  SET_PIN PIN=mag_level VALUE=0
  SET_PIN PIN=mag_dir VALUE=0


```

### 4.5 点亮工作区 2 与工作区 3 下发联调

* 在 `web/app.py` 新增：

  * `POST /api/planar/slice-inject`：执行切片 + 注入 + 安全终检，返回量化统计卡与 `gcode_preview.json`。

  * `GET /api/planar/download/{job_id}`：下载扩展 `.gcode` 文件。

  * `POST /api/moonraker/dispatch`：**受 `AI4D_ENABLE_DEVICE_CONTROL=1` 与安全终检双重门控**，代理调用 Moonraker `POST /server/files/upload` 上传扩展 G 代码并按需触发 `POST /printer/print/start`。

* 在 `web/static/js/gcode_viewer.js` 实现工作区 2 的 Three.js 逐层着色轨迹预览器（层高进度滑块、`T0` 路径过滤、宏注入点高亮），点击“推送至打印机”自动跳转工作区 3 完成上传与 Fluidd 监控打印。

### 4.6 阶段 3 验收标准

* `tests/test_gcode_injector.py` 验证：`T0` 跨分区打断与 `E` 守恒（误差 $< 10^{-5}$）、`T1` 路径零注入、时空提前补偿准确、空移/结束自动 `MAG_OFF`、超安全占空比拦截、`gcode_preview.json` 结构完整。

* 端到端全流程验收：在 `http://localhost:8092` 完成“选蝴蝶预设或自然语言生成 → 3D 预览微调极性 → 切片与时空补偿注入 → 逐层着色轨迹仿真 → 通过 Moonraker 推送至 Voron Tridex 打印 / 测试一键急停”。