#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: ./run.sh [PERSONA|all] [txt|yaml] [QUESTIONS] [options]"
    echo "Default: persona_1 yaml. See README.md for setup and comparison commands."
    exit 0
fi
if [[ $# -eq 0 ]]; then
    set -- persona_1 yaml
fi
if [[ ! -x "$root/Persona_Bridging/.venv/bin/python" ]]; then
    echo "Install the bridging environment using the setup commands in README.md." >&2
    exit 1
fi
if [[ ! -f "$root/.env" ]]; then
    echo "Copy .env.example to .env and configure the model endpoints first." >&2
    exit 1
fi
exec "$root/Persona_Bridging/run_persona.sh" "$@"
