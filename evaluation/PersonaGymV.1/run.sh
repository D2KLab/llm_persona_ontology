#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
    txt|yaml) representation="$1"; shift ;;
    -h|--help)
        echo "Usage: ./run.sh txt|yaml [--dry-run] [--start-number N] [--end-number N]"
        exit 0 ;;
    *)
        echo "Usage: ./run.sh txt|yaml [options]. See PersonaGym/README.md." >&2
        exit 2 ;;
esac
if [[ ! -x "$root/.venv/bin/python" ]]; then
    echo "Install the PersonaGym environment using README.md." >&2
    exit 1
fi
exec "$root/.venv/bin/python" -u "$root/code/resume.py" --representation "$representation" "$@"
