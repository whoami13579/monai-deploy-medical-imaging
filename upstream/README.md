# Pinned upstream examples

The two directories were copied byte for byte from the Apache-2.0 licensed [Project MONAI Deploy App SDK 3.5.0 tag](https://github.com/Project-MONAI/monai-deploy-app-sdk/tree/b37d0946c9b2d2e8d52e7a85134599e07e2079cf/examples/apps), commit `b37d0946c9b2d2e8d52e7a85134599e07e2079cf`.
Use `sha256sum -c upstream/SHA256SUMS` from the repository root to verify their integrity. Their copyright headers and [Apache license](../LICENSE) accompany the copies. The baseline MedNIST source at this revision has an additional DICOM text SR writer following its two classification operators. The untouched baseline thus produces a class-name JSON string and a DICOM SR output when run locally.
