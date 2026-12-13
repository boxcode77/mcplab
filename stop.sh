#!/usr/bin/env bash
# Ferma l'engine.
set -euo pipefail
NO_ENGINE=1 source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
engine stop
