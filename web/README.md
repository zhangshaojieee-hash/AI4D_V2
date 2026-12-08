# AI4D Web Workbench

这是 AI4D 项目的独立 Web 工作台，包含：

- Instruct-Particulate Gradio Demo 嵌入入口；
- 官方输出的 Particulate Adapter 检查；
- Structure JSON 审核流程入口；
- MotionIntent schema 和关节范围离线验证；
- OpenAI 兼容视觉模型的内存态配置、连接测试和候选建议；
- G-code 只读查看与轨迹预览；
- Moonraker/Klipper 状态读取。

端到端推理结果修正的目标流程、候选生命周期、集成边界、源码审查风险和验收条件见 [`docs/inference-result-correction-workflow.md`](../docs/inference-result-correction-workflow.md)。该文档是设计目标，不代表修正引擎已集成或 Web 已能生成修正资产。

## 启动

Linux 下可直接在终端运行 `web/start.sh`：

```bash
./web/start.sh
```

默认打开 `http://localhost:8092`。脚本支持 `./web/start.sh status` 查看状态、`./web/start.sh stop` 停止服务。默认日志位于 `~/.cache/ai4d-web/web.log`。可用 `AI4D_PYTHON` 指定 Python，或用 `AI4D_WEB_PORT` 修改端口。

网页侧栏“Web 服务”提供重启与关闭按钮。关闭仅停止 Web 工作台，不会关闭电脑或 Instruct-Particulate Demo。重启重新载入代码并清除内存中的模型 API Key。若服务由旧命令启动，页面按钮同样可操作当前 Web 进程；若使用 `start.sh`，脚本可管理首次启动、状态与停止。脚本检测到端口已被其他进程占用时不会杀进程。

可选环境变量：

- `PARTICULATE_URL`：官方 Gradio Demo 地址，默认 `http://localhost:7860`；
- `AI4D_OFFICIAL_OUTPUT_ROOT`：官方推理输出根目录；默认跟随 `INSTRUCT_PARTICULATE_OUTPUT_ROOT`，否则使用 Instruct-Particulate 的默认数据目录；
- `AI4D_WEB_COMPLETION_URL`：Instruct-Particulate 推理完成通知地址，默认 `http://127.0.0.1:8092/api/inference/complete`；
- `MOONRAKER_URL`：Moonraker 地址，仅用于状态读取；
- `AI4D_ENABLE_DEVICE_CONTROL=1`：当前版本仍不会发送设备命令，仅保留后端安全门。

## 安全边界

模型输出、适配器结果和 MotionIntent 都是候选或验证产物。MotionIntent 校验不会改变审批状态，也不会生成 G-code、PWM、电流、磁场或 Klipper 命令。Moonraker 页面默认只读取状态，控制按钮保持锁定。

模型 API 在侧边栏“设置”页配置，使用兼容 Chat Completions 的 Base URL、模型名称和 API Key。配置只保存在 Web 服务进程内存，重启服务即清除；Key 不回传页面、不写浏览器存储或磁盘。连接测试向 `/v1/chat/completions` 发送一条简短文本请求，以验证与候选生成相同的接口路径；候选生成也请求该端点并使用 JSON object 响应模式，再由本地 JSON Schema 严格校验。图片仅接受 PNG/JPEG/WebP 且单张不超过 8 MB，只随本次请求转发。

模型请求由 Web 后端所在主机出站。若浏览器可访问网站但 Web 后端环境报 `Network is unreachable` 或超时，应检查该主机的路由、DNS 或为启动进程配置标准 `HTTPS_PROXY`/`HTTP_PROXY` 环境变量，而不是调整浏览器跨域设置。WSL 用户可按本机代理软件的配置将代理地址传给 `web/start.sh`，然后重启服务；不要在命令历史、日志或聊天中暴露含凭据的代理 URL。

模型建议在“模型工作台”中生成。结构修正只返回待审核候选；MotionIntent 建议要求同目录下 `human_review.json` 已 `approved_for_planning` 且七项检查全通过。候选必须通过服务端 Schema 检查，运动候选还要通过关节范围检查。结果不会自动落盘、批准、改写官方结构或产生设备命令。只连接可信服务，并先确认其数据保留策略。

当前结构修正模型候选是单关节字段提案，尚未集成批量几何修复、候选动画/标注 GLB 构建和独立二进制验证。不要将模型建议或现有方向示意图视为已验证的几何修复。目标中的完整审核、修正资产构建与对比由上述流程设计定义；原始官方文件保持只读，修正候选必须独立保存并由人工明确接受或拒绝。

Instruct-Particulate 推理完成后由其服务端回调通知 Web 工作台；工作台按本次回调中的输出目录生成或读取 `structure.json`，不会扫描并猜测“最新文件”。两项服务必须运行在同一台主机，并使用相同的官方输出目录配置。默认通知地址适用于 Web 工作台端口 8092；修改端口时需同步设置 `AI4D_WEB_COMPLETION_URL`。通知只接受 loopback 来源，输出目录必须位于 `AI4D_OFFICIAL_OUTPUT_ROOT` 下。页面会轮询任务并自动填入 Structure 路径，但 Structure 仍需人工审核。

最近 100 条完成任务索引持久化在官方输出根目录的 `.ai4d-inference-tasks.json`。首页当前任务和模型工作台每 2.5 秒从同一接口同步最新结果；页面刷新或 Web 重启后会从索引恢复。Demo iframe 在宽屏下使用更高、更宽的工作区，小屏下切为单列。