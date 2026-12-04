# Execution evidence

| Directory | Contents |
| --- | --- |
| [environment](environment/) | Host and container checks, package versions, Git preparation and upstream integrity |
| [lab1](lab1/) | Local execution logs, PNG outputs, stage visualizations, pixel comparison and upstream diff |
| [lab2](lab2/) | Official archive and dataset hashes, TorchScript inspection, actual per-image JSON, logs and threshold rerun |
| [lab3](lab3/) | Packager and Runner logs, observed tags, manifests, output artifacts and local/MAP comparisons |
| [tests](tests/) | Final unit, integration and deployment reports, plus the first unsuccessful deployment attempts |
| [screenshots](screenshots/) | WSLg X11 screenshots of windows displaying excerpts of genuine execution transcripts |

The official Simple Imaging input is [the upstream sample](../upstream/simple_imaging_app/input/brain_mr_input.jpg). MedNIST input images and weights are retrieved locally with `scripts/download_assets.sh`. Execution transcripts replace local workspace paths and redact signed registry URL query values. Histories marked as attempts retain the failure or interruption that preceded the final verification.
