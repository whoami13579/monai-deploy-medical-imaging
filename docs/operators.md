# Operator ports

## Simple Imaging baseline and extension

| Source | Source port | Destination | Destination port | Payload |
| --- | --- | --- | --- | --- |
| Input path | File system | Sobel | Source setting | RGB JPEG or image directory |
| Sobel | `out1` | Median | `in1` | H×W×3 float64 NumPy array for the official input |
| Median (baseline) | `out1` | Gaussian | `in1` | H×W×3 float64 NumPy array |
| Median (modified) | `out1` | IntensityClipping | `in1` | H×W×3 float64 NumPy array |
| IntensityClipping | `out1` | Gaussian | `in1` | H×W×3 float64 NumPy array, bounded to [0, 0.12] |
| Gaussian | `out1` (optional) | File system | Output directory | 8-bit RGB `final_output.png` |

```mermaid
flowchart LR
    JPEG["Official JPEG"] --> S["Sobel"]
    S -->|"out1 → in1"| M["Median"]
    M -->|"out1 → in1 · baseline"| G["Gaussian"]
    M -->|"out1 → in1 · modified"| C["IntensityClipping"]
    C -->|"out1 → in1"| G
    G --> PNG["final_output.png"]
```

The upstream payloads are NumPy arrays without attached metadata. The clipping operator also accepts a MONAI Deploy `Image` and returns a new `Image` with unchanged metadata entries for consumers using that contract.

## MedNIST refactor

| Source | Source port | Destination | Destination port | Payload |
| --- | --- | --- | --- | --- |
| Input path | File system | Loader | Source setting | One 64×64 JPEG or PNG |
| Loader | `image` | Inference | `image` | SDK `Image` holding a grayscale uint8 array and filename |
| Inference | `prediction` | ConfidenceCheck | `prediction` | Prediction, score, image name, SHA-256, forward timing |
| ConfidenceCheck | `result` | ResultWriter | `result` | Same fields plus a boolean review flag |
| ResultWriter | File system | Output directory | `output.json` | Validated JSON object |

```mermaid
flowchart LR
    I["JPEG / PNG"] --> L["Loader"]
    L -->|"image → image"| N["Inference"]
    N -->|"prediction → prediction"| C["ConfidenceCheck"]
    C -->|"result → result"| W["ResultWriter"]
    W --> O["output.json"]
```
