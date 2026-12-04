#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
check() {
    printf '\n$'
    printf ' %q' "$@"
    printf '\n'
    "$@" || printf 'exit=%s\n' "$?"
}
{
    check uname -srmo
    check sed -n '/^PRETTY_NAME=/p' /etc/os-release
    if command -v cmd.exe >/dev/null; then
        check cmd.exe /c ver
        check bash -c 'wsl.exe -l -v | iconv -f UTF-16LE -t UTF-8'
    fi
    check nvidia-smi
    check docker version
    check docker info --format 'Server={{.ServerVersion}} {{.OperatingSystem}} {{.Architecture}} kernel={{.KernelVersion}} storage={{.Driver}} default-runtime={{.DefaultRuntime}} {{range $name, $_ := .Runtimes}}runtime={{$name}} {{end}}'
    check docker buildx version
    check nvidia-ctk --version
    check python --version
    check monai-deploy --help
    check python -m pip show monai-deploy-app-sdk
    check python -m pip show holoscan holoscan-cli
    check python -m pip show holoscan-cu12 monai torch numpy
    check python -m pip check
    # Capture homework tags only to avoid publishing names of unrelated local images.
    check docker images --filter 'reference=homework-*'
} 2>&1 | sed "s|$PWD|<repo>|g" | tee "$directory/environment.log"
