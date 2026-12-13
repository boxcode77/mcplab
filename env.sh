# Regia dei progetti engine / mcp-servers / hosts. Da usare con:  source env.sh
# Funziona sia in zsh (default su macOS) sia in bash.
#
# Ogni progetto ha il proprio .venv: qui non se ne attiva nessuno.
#   - avvia il motore (engine/engine.sh start) se non è già attivo
#   - definisce i comandi:  engine {start|stop|status|logs}   host "domanda"
#
# Per non avviare il motore:  NO_ENGINE=1 source env.sh

if [ -n "${ZSH_VERSION:-}" ]; then
  _ENV_SELF="${(%):-%x}"
else
  _ENV_SELF="${BASH_SOURCE[0]}"
fi
export MCP_ROOT="$(cd "$(dirname "$_ENV_SELF")" && pwd)"
unset _ENV_SELF

# Pulizia di quanto lasciato da versioni precedenti di questo file (venv comune,
# template nella root, Goose), nel caso il terminale le abbia già caricate.
if [ "${VIRTUAL_ENV:-}" = "$MCP_ROOT/.venv" ] && command -v deactivate >/dev/null 2>&1; then
  deactivate
fi
unset MLX_CHAT_TEMPLATE PROJECT_ROOT GOOSE_PROVIDER GOOSE_MODEL \
      OPENAI_HOST OPENAI_BASE_PATH OPENAI_API_KEY

# Motore d'inferenza (letto da engine/engine.sh)
export MLX_MODEL="mlx-community/Qwen3-4B-4bit"
export MLX_PORT=8000

# Host -> motore locale (API OpenAI-compatibile)
export LLM_BASE_URL="http://localhost:$MLX_PORT/v1"
export LLM_MODEL="$MLX_MODEL"

engine() {
  "$MCP_ROOT/engine/engine.sh" "$@"
}

host() {
  "$MCP_ROOT/hosts/python/.venv/bin/python" "$MCP_ROOT/hosts/python/host.py" "$@"
}

if [ -z "${NO_ENGINE:-}" ]; then
  engine start
fi
