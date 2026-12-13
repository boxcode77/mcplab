#!/usr/bin/env bash
# Gestione del motore d'inferenza (mlx-openai-server) in background.
#
# Uso:
#   ./engine.sh start    avvia il motore (se non è già attivo) e attende che sia pronto
#   ./engine.sh stop     ferma il motore
#   ./engine.sh status   dice se il motore risponde
#   ./engine.sh logs     segue il log in tempo reale (Ctrl+C per uscire)
#   ./engine.sh version  versione dell'engine (file VERSION) e di mlx-openai-server
#
# Due modalità:
#   - multi-modello (default): legge MLX_CONFIG (default: models.yaml qui accanto);
#     i modelli si caricano alla prima richiesta, uno alla volta in memoria.
#     La porta in models.yaml deve coincidere con MLX_PORT.
#   - modello singolo: se MLX_CONFIG è vuoto o il file non esiste. Variabili:
#     MLX_MODEL, MLX_TOOL_PARSER, MLX_REASONING_PARSER, MLX_CONTEXT_LENGTH,
#     MLX_CHAT_TEMPLATE (default: templates/<nome-modello>.fixed.jinja, se esiste)

set -euo pipefail

ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_BIN="$ENGINE_DIR/.venv/bin"

MLX_CONFIG="${MLX_CONFIG-$ENGINE_DIR/models.yaml}"
MLX_MODEL="${MLX_MODEL:-mlx-community/Qwen3-4B-4bit}"
MLX_PORT="${MLX_PORT:-8000}"
MLX_TOOL_PARSER="${MLX_TOOL_PARSER:-qwen3}"
MLX_REASONING_PARSER="${MLX_REASONING_PARSER:-qwen3}"
MLX_CONTEXT_LENGTH="${MLX_CONTEXT_LENGTH:-16384}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-300}"   # secondi: il primo avvio può scaricare il modello

# Chat template corretto (generato con fix_chat_template.py), se presente
_DEFAULT_TPL="$ENGINE_DIR/templates/${MLX_MODEL##*/}.fixed.jinja"
if [[ -z "${MLX_CHAT_TEMPLATE:-}" && -f "$_DEFAULT_TPL" ]]; then
  MLX_CHAT_TEMPLATE="$_DEFAULT_TPL"
fi

LOG_DIR="$ENGINE_DIR/logs"
LOG_FILE="$LOG_DIR/engine.log"
PID_FILE="$ENGINE_DIR/.engine.pid"
HEALTH_URL="http://localhost:${MLX_PORT}/v1/models"

is_up() {
  curl -sf -o /dev/null --max-time 2 "$HEALTH_URL"
}

single_model_args() {
  echo "[engine] avvio $MLX_MODEL su porta $MLX_PORT (log: $LOG_FILE)"
  args=(
    launch
    --model-type lm
    --model-path "$MLX_MODEL"
    --tool-call-parser "$MLX_TOOL_PARSER"
    --reasoning-parser "$MLX_REASONING_PARSER"
    --enable-auto-tool-choice
    --context-length "$MLX_CONTEXT_LENGTH"
    --port "$MLX_PORT"
  )
  # Template personalizzato (es. generato da fix_chat_template.py)
  if [[ -n "${MLX_CHAT_TEMPLATE:-}" ]]; then
    if [[ ! -f "$MLX_CHAT_TEMPLATE" ]]; then
      echo "[engine] template non trovato: $MLX_CHAT_TEMPLATE" >&2
      exit 1
    fi
    echo "[engine] chat template: $MLX_CHAT_TEMPLATE"
    args+=(--chat-template-file "$MLX_CHAT_TEMPLATE")
  fi
}

start() {
  if is_up; then
    echo "[engine] già attivo su porta $MLX_PORT"
    return 0
  fi

  if [[ ! -x "$VENV_BIN/mlx-openai-server" ]]; then
    echo "[engine] mlx-openai-server non trovato in $VENV_BIN" >&2
    exit 1
  fi

  mkdir -p "$LOG_DIR"
  local args
  if [[ -n "$MLX_CONFIG" && -f "$MLX_CONFIG" ]]; then
    echo "[engine] avvio multi-modello da $MLX_CONFIG su porta $MLX_PORT (log: $LOG_FILE)"
    args=(launch --config "$MLX_CONFIG")
  else
    single_model_args
  fi

  # Da qui: i percorsi relativi di models.yaml (template, log) valgono rispetto a engine/
  (cd "$ENGINE_DIR" && nohup "$VENV_BIN/mlx-openai-server" "${args[@]}" >>"$LOG_FILE" 2>&1 & echo $! >"$PID_FILE")

  printf "[engine] attendo che il server risponda"

  local waited=0
  while ! is_up; do
    if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo
      echo "[engine] il processo si è fermato. Ultime righe del log:" >&2
      tail -n 20 "$LOG_FILE" >&2
      rm -f "$PID_FILE"
      exit 1
    fi
    if (( waited >= STARTUP_TIMEOUT )); then
      echo
      echo "[engine] timeout dopo ${STARTUP_TIMEOUT}s. Controlla: ./engine.sh logs" >&2
      exit 1
    fi
    printf "."
    sleep 2
    (( waited += 2 ))
  done
  echo
  echo "[engine] pronto su http://localhost:$MLX_PORT/v1"
}

stop() {
  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    local pid
    pid="$(cat "$PID_FILE")"
    kill "$pid"
    # Attende la chiusura (scarica il modello dalla memoria), al massimo 30 s
    local waited=0
    while kill -0 "$pid" 2>/dev/null && (( waited < 30 )); do
      sleep 1
      (( waited += 1 ))
    done
    echo "[engine] fermato (pid $pid)"
  else
    # Fallback: processo avviato a mano o PID file perso
    if pkill -f "mlx-openai-server launch.*(--port $MLX_PORT|--config)"; then
      echo "[engine] fermato"
    else
      echo "[engine] nessun motore in esecuzione"
    fi
  fi
  rm -f "$PID_FILE"
}

version() {
  local server
  server="$("$VENV_BIN/python" -c 'import importlib.metadata as m; print(m.version("mlx-openai-server"))' 2>/dev/null || echo "non installato")"
  echo "[engine] engine $(cat "$ENGINE_DIR/VERSION") · mlx-openai-server $server"
}

status() {
  if is_up; then
    echo "[engine] attivo su http://localhost:$MLX_PORT/v1"
  else
    echo "[engine] non attivo"
    return 1
  fi
}

case "${1:-}" in
  start)  start ;;
  stop)   stop ;;
  status) status ;;
  version) version ;;
  logs)   touch "$LOG_FILE" 2>/dev/null || { mkdir -p "$LOG_DIR"; touch "$LOG_FILE"; }; tail -f "$LOG_FILE" ;;
  *)      echo "Uso: $0 {start|stop|status|logs|version}" >&2; exit 2 ;;
esac