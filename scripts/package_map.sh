#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
variant="${1:?Specify simple-baseline, simple-modified, or mednist}"
shift
out="$directory/maps/$variant"
tag_prefix="homework-$variant"
models=()
case "$variant" in
    simple-baseline) app=upstream/simple_imaging_app ;;
    simple-modified) app=apps/simple_imaging ;;
    mednist) app=apps/mednist; models=(--models .assets/classifier.zip) ;;
    *) printf 'Unknown MAP: %s\n' "$variant" >&2; exit 2 ;;
esac

# Preserve the baseline source and YAML; use the same package pins for both Simple Imaging variants.
if [[ "$variant" == simple-baseline ]]; then
    app="$directory/maps/baseline-source"
    mkdir -p "$app"
    cp upstream/simple_imaging_app/*.py upstream/simple_imaging_app/app.yaml "$app/"
    cp apps/simple_imaging/requirements.txt "$app/"
fi
mkdir -p "$out"
rm -f "$out/tag.txt"
record "$out/package.log" monai-deploy package "$app" -c "$app/app.yaml" \
    -t "$tag_prefix:1.0" --platform x86_64 --cuda 12 --sdk-version 3.5.0 -l DEBUG "${models[@]}" "$@"
if ! awk '/^[[:space:]]*Status:[[:space:]]+Succeeded[[:space:]]*$/ { success=1 } END { exit !success }' "$out/package.log"; then
    printf 'The Packager did not report a successful build for %s. See %s.\n' "$variant" "$out/package.log" >&2
    exit 1
fi
mapfile -t tags < <(docker image ls --filter "reference=$tag_prefix*:1.0" --format '{{.Repository}}:{{.Tag}}')
if [[ ${#tags[@]} != 1 ]]; then
    printf 'Expected one built image for %s, found %s\n' "$tag_prefix" "${#tags[@]}" >&2
    exit 1
fi
printf '%s\n' "${tags[0]}" | tee "$out/tag.txt"
record "$out/images.log" docker images --filter "reference=${tags[0]}"
record "$out/manifest.log" docker run --rm "${tags[0]}" show
