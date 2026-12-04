#!/usr/bin/env bash
# Docker Desktop provides the GPU runtime. The SDK Runner also checks a local CLI.
source "$(dirname "$0")/common.sh"
target=.assets/nvidia-ctk
mkdir -p "$target"
curl -fL --retry 3 https://nvidia.github.io/libnvidia-container/stable/deb/amd64/nvidia-container-toolkit-base_1.17.8-1_amd64.deb -o "$target/base.deb"
printf "%s  %s\n" 36d24f95ae16de034fbf3c6c462f64d6c91532a9b0479527166074c16e2322d7 "$target/base.deb" | sha256sum -c
dpkg-deb -x "$target/base.deb" "$target"
"$target/usr/bin/nvidia-ctk" --version
