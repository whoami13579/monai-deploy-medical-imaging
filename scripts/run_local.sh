#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
simple_input=upstream/simple_imaging_app/input
model=.assets/classifier.zip

run_simple() {
    local variant="$1" app="$2"
    local out="$directory/lab1/$variant"
    rm -f "$out/final_output.png"
    record "$out.log" env HOLOSCAN_INPUT_PATH="$simple_input" HOLOSCAN_OUTPUT_PATH="$out" python "$app/app.py"
    test -s "$out/final_output.png"
    ls -lh "$out/final_output.png"
}

run_mednist() {
    local variant="$1" image="$2" name="$3" threshold="${4:-0.8}"
    local app=apps/mednist
    if [[ "$variant" == baseline ]]; then
        app=upstream/mednist_classifier_monaideploy/mednist_classifier_monaideploy.py
    fi
    local out="$directory/lab2/$name/$variant"
    rm -f "$out/output.json"
    record "$out.log" env HOLOSCAN_INPUT_PATH="$image" HOLOSCAN_MODEL_PATH="$model" \
        HOLOSCAN_OUTPUT_PATH="$out" MEDNIST_THRESHOLD="$threshold" python "$app"
    test -s "$out/output.json"
    cat "$out/output.json"
    printf '\n'
}

case "${1:-all}" in
    simple-baseline) run_simple baseline upstream/simple_imaging_app ;;
    simple-modified) run_simple modified apps/simple_imaging ;;
    mednist)
        run_mednist baseline .assets/input/AbdomenCT_007000.jpeg official
        run_mednist refactored .assets/input/AbdomenCT_007000.jpeg official
        for image in .assets/samples/*/*.jpeg; do
            label="$(basename "$(dirname "$image")")"
            run_mednist baseline "$image" "$label"
            run_mednist refactored "$image" "$label"
        done
        # A 0.1 threshold demonstrates the other policy branch on the same real inference.
        run_mednist refactored .assets/input/AbdomenCT_007000.jpeg policy-low 0.1
        ;;
    all)
        bash scripts/run_local.sh simple-baseline
        bash scripts/run_local.sh simple-modified
        bash scripts/run_local.sh mednist
        ;;
    *) printf 'Usage: %s {simple-baseline|simple-modified|mednist|all}\n' "$0" >&2; exit 2 ;;
esac
