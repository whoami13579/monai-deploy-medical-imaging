#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
bash scripts/environment.sh
sha256sum -c upstream/SHA256SUMS
bash scripts/download_assets.sh
bash scripts/run_local.sh
python -m pytest -m 'unit or integration'
for variant in simple-baseline simple-modified mednist; do
    bash scripts/package_map.sh "$variant"
    bash scripts/run_map.sh "$variant"
done
python -m pytest -m deployment
