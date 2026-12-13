#!/usr/bin/env bash
# Uso:
#   ./start.sh                         avvia l'engine (se serve) e apre l'host interattivo
#   ./start.sh "Che tempo fa a Milano?" una sola domanda
#   ./start.sh --web                   interfaccia web: prova dei tool e chat con il modello
# L'engine carica un modello solo alla prima richiesta (models.yaml, on_demand).
# NO_ENGINE=1 ./start.sh --web          solo i tool, senza engine
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
host "$@"
