#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$SCRIPT_DIR/.venv/bin/python"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 PERSONA|all [txt|yaml|both] [QUESTIONS] [--start-number N] [run_persona.py options...]" >&2
    exit 2
fi
if [[ ! -x "$PYTHON" ]]; then
    echo "Python environment not found: $PYTHON" >&2
    exit 1
fi

persona="$1"
shift
mode="yaml"
if [[ $# -gt 0 && ( "$1" == "txt" || "$1" == "yaml" || "$1" == "both" ) ]]; then
    mode="$1"
    shift
fi

questions=""
if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then
    questions="$1"
    shift
fi

start_number=""
runner_options=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --start-number)
            if [[ $# -lt 2 || ! "$2" =~ ^[0-9]+$ ]]; then
                echo "--start-number requires a positive integer." >&2
                exit 2
            fi
            start_number=$((10#$2))
            if [[ "$start_number" -lt 1 ]]; then
                echo "--start-number requires a positive integer." >&2
                exit 2
            fi
            shift 2
            ;;
        *)
            runner_options+=("$1")
            shift
            ;;
    esac
done
if [[ -n "$start_number" && "$persona" != "all" ]]; then
    echo "--start-number is only supported with all." >&2
    exit 2
fi

run_one() {
    local name="$1"
    shift
    if [[ -n "$questions" ]]; then
        "$PYTHON" "$SCRIPT_DIR/run_persona.py" \
            --persona "$name" --mode "$mode" --questions "$questions" "$@"
    else
        "$PYTHON" "$SCRIPT_DIR/run_persona.py" \
            --persona "$name" --mode "$mode" "$@"
    fi
}

if [[ "$persona" == "all" ]]; then
    count=0
    while IFS= read -r name; do
        [[ "$name" =~ ^persona_[0-9]+$ ]] || continue
        if [[ -n "$start_number" && $((10#${name#persona_})) -lt "$start_number" ]]; then
            continue
        fi
        count=$((count + 1))
        echo "[$count] Running $name ($mode)"
        run_one "$name" ${runner_options[@]+"${runner_options[@]}"}
    done < <("$PYTHON" "$SCRIPT_DIR/run_persona.py" --list | sort -t_ -k2,2n)
    if [[ "$count" -eq 0 ]]; then
        echo "No matched numbered personas found${start_number:+ at or above $start_number}." >&2
        exit 1
    fi
    echo "Finished $count personas."
else
    run_one "$persona" ${runner_options[@]+"${runner_options[@]}"}
fi
