#!/bin/bash
set -e
out=runs/experiments/static
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

run_replays() {
    local mode=$1
    shift
    for scenario in clean fast hard still; do
        local flags=()
        case "$scenario" in
            fast) flags=(--preset fast) ;;
            hard) flags=(--view hard) ;;
            still) flags=(--still) ;;
        esac
        .venv/bin/python -m src.app.live_sim "$@" "${flags[@]}" --json "$out/${scenario}_$mode.json" > "$out/${scenario}_$mode.log"
    done
}

run_replays base
run_replays fusion --static-data data/cache/fewshot_dataset.npz
run_replays learned --static-data data/cache/fewshot_dataset.npz --dynamic-checkpoint "$out/dynamic/ensemble.pt"
run_replays split --stroke-gate --static-data data/cache/fewshot_dataset.npz --dynamic-checkpoint "$out/dynamic/ensemble.pt"
.venv/bin/python -m runs.experiments.static.compare
