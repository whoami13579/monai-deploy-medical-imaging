#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
mkdir -p .assets
archive=.assets/mednist_classifier_data.zip
dataset=.assets/MedNIST.tar.gz
if [[ $# -gt 0 ]]; then
    cp -- "$1" "$archive"
elif [[ ! -s "$archive" ]]; then
    url='https://drive.google.com/uc?export=download&id=1IoEJZFFixcNtPPKeKZfD_xSJSFQCbawl'
    if ! curl -fL --retry 2 "$url" -o "$archive.part" ||
        ! printf '%s  %s\n' 29f42f088e9c1a6b8154c3c95f9e1a08c75de35a9a5745275bc57f955c56a730 "$archive.part" | sha256sum --status -c; then
        printf '%s\n' "Download mednist_classifier_data.zip from the official Drive notebook link with your authorized account, then pass its path to this script." >&2
        exit 1
    fi
    mv "$archive.part" "$archive"
fi
if [[ ! -s "$dataset" ]]; then
    curl -fL --retry 3 'https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/MedNIST.tar.gz' -o "$dataset.part"
    mv "$dataset.part" "$dataset"
fi
sha256sum -c scripts/archives.sha256
python - <<'PY'
from pathlib import Path
from tarfile import open as open_tar
from zipfile import ZipFile

root = Path(".assets")
with ZipFile(root / "mednist_classifier_data.zip") as archive:
    for entry in ("classifier.zip", "input/AbdomenCT_007000.jpeg"):
        output = root / entry
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(archive.read(entry))

with open_tar(root / "MedNIST.tar.gz") as archive:
    for label in ("AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT"):
        member = f"MedNIST/{label}/000000.jpeg"
        output = root / "samples" / label / "000000.jpeg"
        output.parent.mkdir(parents=True, exist_ok=True)
        with archive.extractfile(member) as source:
            output.write_bytes(source.read())
PY
sha256sum -c scripts/assets.sha256
