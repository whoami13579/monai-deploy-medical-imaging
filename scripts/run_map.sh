#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
variant="${1:?Specify simple-baseline, simple-modified, or mednist}"
shift
out="$directory/maps/$variant"
tag="$(cat "$out/tag.txt")"
case "$variant" in
    simple-baseline|simple-modified)
        input=upstream/simple_imaging_app/input; file=final_output.png; name=result ;;
    mednist)
        input="${1:-.assets/input/AbdomenCT_007000.jpeg}"
        name="${2:-official}"
        file=output.json
        if [[ -f "$input" ]]; then
            # Holoscan CLI 3.10 accepts a directory mount even for one input image.
            input_dir="$(mktemp -d "$out/input.XXXXXXXX")"
            input_copy="$input_dir/$(basename "$input")"
            trap 'rm -f -- "$input_copy"; rmdir -- "$input_dir"' EXIT
            cp -- "$input" "$input_copy"
            input="$input_dir"
        fi ;;
    *) exit 2 ;;
esac
result="$out/$name"
mkdir -p "$result"
rm -f "$result/$file"
record "$out/$name.log" monai-deploy run "$tag" -i "$input" -o "$result" --rm -l DEBUG
test -s "$result/$file"
ls -lh "$result/$file"
