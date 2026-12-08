#!/usr/bin/env bash
set -euo pipefail

WEB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$WEB_DIR/.." && pwd)"
PYTHON="${AI4D_PYTHON:-/home/duojie/miniforge3/envs/particulate-env/bin/python}"
WEB_PORT="${AI4D_WEB_PORT:-8092}"
RUN_DIR="${XDG_RUNTIME_DIR:-$HOME/.cache}/ai4d-web"
PID_FILE="$RUN_DIR/web.pid"
LOG_FILE="$RUN_DIR/web.log"

mkdir -p "$RUN_DIR"

is_managed_web_running() {
  [[ -f "$PID_FILE" ]] || return 1
  local pid
  pid="$(<"$PID_FILE")"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
  tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | rg -q 'python.*web\.app'
}

port_is_listening() {
  command -v ss >/dev/null && ss -H -ltn "sport = :$WEB_PORT" | rg -q LISTEN
}

case "${1:-start}" in
  start)
    if is_managed_web_running; then
      echo "AI4D Web 已运行，PID $(<"$PID_FILE")，地址 http://localhost:$WEB_PORT"
      exit 0
    fi
    if port_is_listening; then
      echo "端口 $WEB_PORT 已被占用。为避免误停其他程序，请先检查占用者或设置 AI4D_WEB_PORT。" >&2
      exit 1
    fi
    if [[ ! -x "$PYTHON" ]]; then
      echo "找不到 Python：$PYTHON。可通过 AI4D_PYTHON 指定解释器。" >&2
      exit 1
    fi
    (
      cd "$PROJECT_ROOT"
      export AI4D_WEB_PORT="$WEB_PORT"
      export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
      nohup "$PYTHON" -m web.app >>"$LOG_FILE" 2>&1 < /dev/null &
      echo "$!" >"$PID_FILE"
    )
    for _ in $(seq 1 30); do
      if curl -fsS "http://127.0.0.1:$WEB_PORT/api/health" >/dev/null 2>&1; then
        echo "AI4D Web 已启动：http://localhost:$WEB_PORT"
        echo "日志：$LOG_FILE"
        exit 0
      fi
      sleep 1
    done
    echo "Web 服务启动失败，查看日志：$LOG_FILE" >&2
    exit 1
    ;;
  stop)
    if ! is_managed_web_running; then
      rm -f "$PID_FILE"
      echo "未发现由此脚本启动的 Web 服务。"
      exit 0
    fi
    pid="$(<"$PID_FILE")"
    kill "$pid"
    for _ in $(seq 1 15); do
      if ! kill -0 "$pid" 2>/dev/null; then
        rm -f "$PID_FILE"
        echo "Web 进程已停止（PID $pid）。"
        exit 0
      fi
      sleep 1
    done
    echo "已发送停止信号，但 PID $pid 仍存在；未删除 PID 记录。" >&2
    exit 1
    ;;
  status)
    if is_managed_web_running; then
      echo "运行中，PID $(<"$PID_FILE")，http://localhost:$WEB_PORT"
    else
      echo "未运行"
    fi
    ;;
  restart)
    "$0" stop
    "$0" start
    ;;
  *)
    echo "用法：$0 [start|stop|restart|status]" >&2
    exit 2
    ;;
esac
