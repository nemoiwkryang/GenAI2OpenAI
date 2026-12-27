#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-31100}"
LOG_FILE="${LOG_FILE:-$REPO_DIR/genai2api.log}"

export GENAI_TOKEN="${GENAI_TOKEN:-techpie}"
export GENAI_MODEL_CONCURRENCY="${GENAI_MODEL_CONCURRENCY:-6}"
export GENAI_MODEL_CONCURRENCY_MAP="${GENAI_MODEL_CONCURRENCY_MAP:-qwen-instruct=8,chatglm=8,deepseek-pro=6,kimi-k3=4}"
export GENAI_RATE_LIMIT_RETRIES="${GENAI_RATE_LIMIT_RETRIES:-2}"
export GENAI_EMPTY_TOOL_RETRIES="${GENAI_EMPTY_TOOL_RETRIES:-6}"

cd "$REPO_DIR"

check_techpie_scripts_dir() {
  local default_dir="${HOME}/.agents/skills/shanghaitech-updates/scripts"
  if [[ "${GENAI_TOKEN:-}" == techpie && -z "${TECHPIE_SCRIPTS_DIR:-}" && ! -f "$default_dir/techpie_session.py" ]]; then
    cat >&2 <<'EOF'
[WARN] GENAI_TOKEN=techpie 但未设置 TECHPIE_SCRIPTS_DIR，且默认路径不存在 techpie_session.py。
TechPie 无密码登录依赖外部项目 techpie-bridge（独立于本仓库）：
  1. git clone https://github.com/nemoiwkryang/techpie-bridge
  2. export TECHPIE_SCRIPTS_DIR=<techpie-bridge 仓库路径>/scripts
或将 .env 中的 GENAI_TOKEN 改为 eyJ... JWT 或 学号@密码 凭据模式。
EOF
  fi
}


existing_pid() {
  pgrep -f "python.*main\.py.*--port[= ]$PORT" | head -n 1 || true
}

case "${1:-}" in
  --status)
    pid="$(existing_pid)"
    if [[ -n "$pid" ]]; then
      echo "shanghaitech-genai2api is running (PID $pid, port $PORT)"
      exit 0
    else
      echo "shanghaitech-genai2api is NOT running (port $PORT)"
      exit 1
    fi
    ;;
  --stop)
    pid="$(existing_pid)"
    if [[ -n "$pid" ]]; then
      kill "$pid"
      echo "Stopped shanghaitech-genai2api (PID $pid)"
    else
      echo "Not running"
    fi
    exit 0
    ;;
  --daemon)
    check_techpie_scripts_dir
    pid="$(existing_pid)"
    if [[ -n "$pid" ]]; then
      echo "Already running (PID $pid, port $PORT)"
      exit 0
    fi
    setsid -f "$REPO_DIR/.venv/bin/python" -u "$REPO_DIR/main.py" --port "$PORT" >>"$LOG_FILE" 2>&1 </dev/null
    sleep 1
    pid="$(existing_pid)"
    echo "Started shanghaitech-genai2api in background (PID ${pid:-unknown}, port $PORT, log: $LOG_FILE)"
    exit 0
    ;;
esac

pid="$(existing_pid)"
if [[ -n "$pid" ]]; then
  echo "shanghaitech-genai2api 已在运行中 (PID: $pid, 端口: $PORT)"
  echo "日志文件: $LOG_FILE"
  echo "按 Ctrl+C 退出查看，或输入 r 重启服务 / q 退出："
  read -r -t 10 ans || ans=""
  if [[ "$ans" == "r" || "$ans" == "R" ]]; then
    kill "$pid" || true
    sleep 1
  else
    exit 0
  fi
fi

echo "正在启动 shanghaitech-genai2api (TechPie 无密码模式, 端口: $PORT)..."
check_techpie_scripts_dir
exec "$REPO_DIR/.venv/bin/python" -u "$REPO_DIR/main.py" --port "$PORT" 2>&1 | tee -a "$LOG_FILE"
