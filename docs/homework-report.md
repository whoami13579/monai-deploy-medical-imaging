# MONAI Deploy 醫學影像部署作業

Medical Imaging AI Application Development with MONAI Deploy

[https://github.com/whoami13579/monai-deploy-medical-imaging](https://github.com/whoami13579/monai-deploy-medical-imaging)

## 1. 作業目標與背景

依據課程講義《20261201_MONAI_Deploy.pdf》投影片 7、9、17–32，本作業先執行官方 Simple Imaging 範例並修改 Operators，再將 MedNIST 預訓練模型整合至可部署的 Application，最後建立 MONAI Application Package（MAP），驗證本機與容器的輸出。各階段分別以程式差異、輸出檔、執行紀錄及測試結果佐證。

## 2. 開發與執行環境

**表 1　開發與執行環境**

| 項目 | 實測環境 |
| --- | --- |
| 主機 | Windows 11（10.0.26300.9974）、WSL2 Ubuntu 26.04.1 LTS x86_64 |
| GPU | NVIDIA GeForce GTX 1660、6 GiB、Windows 驅動 610.88 |
| 容器 | Docker Desktop 4.89.0、Engine 29.7.2、NVIDIA runtime |
| Python | CPython 3.12.10，隔離虛擬環境 |
| SDK | MONAI Deploy App SDK 3.5.0、holoscan-cu12 3.10.0、holoscan-cli 3.10.0 |
| 應用套件 | MONAI 1.5.1、NumPy 1.26.4、scikit-image 0.25.2、Pillow 11.3.0 |
| 本機推論 | PyTorch 2.8.0+cpu，CUDA Runtime wheel 12.8.90 提供 SDK 所需函式庫 |

以 `bash scripts/setup.sh` 建立隔離環境，並以 `bash scripts/environment.sh` 記錄 NVIDIA、Docker、CLI 與套件版本。`pip check` 未回報相依性錯誤。SDK 支援 Python 3.10–3.13。此處的 Holoscan wheel 要求 NumPy < 2，安裝套件名為 `holoscan-cu12`，Python 匯入名稱為 `holoscan`。

固定上游版本為 SDK 3.5.0，提交雜湊為 `b37d0946c9b2d2e8d52e7a85134599e07e2079cf`。兩份上游範例均以 `sha256sum -c upstream/SHA256SUMS` 驗證。詳見[環境紀錄](../evidence/environment/environment.log)及[上游比對紀錄](../evidence/environment/upstream-verification.log)。

## 3. MONAI Deploy 系統架構

`Application.compose()` 建立 Operators，並以 `add_flow()` 指定來源與目的埠的對應關係（Port Mapping）。兩個 Application 皆在來源 Operator 使用 `CountCondition(1)`，讓單張影像流程執行一次。Holoscan 依節點的執行條件與連接埠資料就緒狀態排程。

本機與 MAP 共用相同的 Operator 資料契約，輸入、輸出及適用的模型路徑由 `HOLOSCAN_*` 等設定提供。Packager 將程式、YAML、相依套件及所需的模型整合至 MAP。Runner 依 `app.json` 與 `pkg.json` 設定資源並掛載輸入與輸出。圖 1、圖 4 與圖 6 分別呈現影像處理、模型推論與封裝執行的資料流。

## 4. Lab 1：官方 Simple Imaging App

```bash
bash scripts/run_local.sh simple-baseline
```

入口為 `upstream/simple_imaging_app/app.py`。SobelOperator 讀取官方 JPEG 的前三個通道並計算邊緣梯度。MedianOperator 呼叫 `median(data_in)`，沿用 scikit-image 的預設 footprint。GaussianOperator 以 `sigma=0.2`、`channel_axis=2` 進行平滑，並將結果轉為 8 位元 RGB PNG。Sobel 至 Median、Median 至 Gaussian 的連接均為 `out1 → in1`。Gaussian 宣告可選的 `out1` 並自行寫檔，圖中的 PNG 是檔案系統輸出。

![原版與修改版資料流。Sobel 和 Gaussian 沿用原版程式，修改版以 5×5×1 Median 接上新增的 IntensityClipping。](figures/lab1-pipelines.svg)

*圖 1　Simple Imaging 原版與修改版的 Operator 資料流與 Port Mapping*

[原版執行紀錄](../evidence/lab1/baseline.log)顯示三個節點完成排程。[`final_output.png` 的原版輸出](../evidence/lab1/baseline.png)為 512×416×3（H×W×C）的 `uint8` 影像，最大像素通道值為 88。

## 5. Lab 1：Operator 修改與擴充

```bash
bash scripts/run_local.sh simple-modified
```

**表 2　Simple Imaging 修改項目與設計動機**

| 修改項目 | 設計動機 |
| --- | --- |
| Median 改用 5×5×1 footprint | 擴大高與寬方向的濾波鄰域，避免中值運算混合 RGB 通道。 |
| 將 kernel size 參數化 | 以 `kernel_size` 調整空間範圍，方便在其他 Application 重用同一 Operator。 |
| 新增 IntensityClippingOperator | 限制較大的邊緣幅值，示範如何以明確的輸入、輸出契約擴充資料流。 |
| 保留 Sobel 與 Gaussian | 沿用既有讀檔、邊緣偵測、平滑及寫檔功能，只調整必要節點與連接。 |

原版沿用上游呼叫的預設 footprint，修改版則以 `kernel_size=5` 明確建立 5×5×1 footprint。空間濾波取同一通道內相鄰位置的中值。若鄰域跨越通道軸，同一位置附近的 R、G、B 值可能一併參與排序。較大的空間鄰域有助於減少局部雜訊，也可能削弱細小邊緣及紋理。

### 裁切範圍與資料契約

```python
result = np.clip(array, 0.0, 0.12)
```

裁切位於 Median 與 Gaussian 之間（圖 1）。低於 0.0 或高於 0.12 的值分別限制在對應的上下界，區間內的值保留。0.12 是手動選定的實驗參數，用於示範 Operator 擴充。本 Lab 評估軟體的重用與擴充能力，影像處理品質最佳化與診斷效益均未納入評估。

裁切 Operator 透過 `OperatorSpec` 宣告 `in1` 與 `out1`，並在 `compute()` 內接收及送出資料。它接受非空、數值有限的 H×W×3 浮點陣列，保留形狀與資料型別。若傳入 SDK `Image`，回傳的新物件會保留 metadata。官方樣本實際在節點間傳遞 `float64` NumPy 陣列。

## 6. Lab 1：結果比較與問題回答

![官方輸入、原版輸出與修改版輸出並排比較。](../evidence/lab1/comparison.png)

*圖 2　官方輸入影像及兩版 Simple Imaging 的 PNG 輸出*

兩版 PNG 的維度與資料型別一致。共有 106,238 個像素至少一個通道改變，通道最大絕對差為 62，平均絕對差約 1.8865。兩個 PNG 的位元組不同。修改版輸出的最大通道值為 30。裁切前有 26,970 個中間通道值高於 0.12。`scripts/render_lab1.py` 重建中間階段，所得 Gaussian PNG 與修改版 Application 的實際輸出逐像素一致。詳見[比較數據](../evidence/lab1/comparison.json)、[階段紀錄](../evidence/lab1/stages.log)、[程式差異](../evidence/lab1/baseline-vs-modified.diff)與[本機執行截圖](../evidence/screenshots/lab1.png)。

![Sobel、中值濾波、裁切與 Gaussian 四個階段的影像。](../evidence/lab1/stages.png)

*圖 3　修改版各處理階段的中間影像*

**若改用 AI inference，哪些 Operators 可保留？** 可將 Sobel 的讀檔職責抽為 Loader，保留像素與必要的 metadata。若模型指定相同前處理，或後處理目標是適合平滑的影像，Median、Clipping 與 Gaussian 皆可重用。其餘情境應採用模型指定的轉換。分類流程需加入 Inference 與 ResultWriter，分別處理張量推論與結構化結果寫入。現有 Gaussian 的寫檔契約僅適用於 RGB PNG。

## 7. Lab 2：MedNIST 預訓練模型

```bash
bash scripts/download_assets.sh
bash scripts/run_local.sh mednist
```

依官方 prebuilt notebook 提供的下載來源取得 28,567,284 bytes 的 archive，核對 Drive metadata 所列的 SHA-256，並驗證其內的 `classifier.zip` 與官方樣本。結果欄位以模型檔案的完整 SHA-256 識別版本。TorchScript archive format 3 為序列化格式版本。另從 Project MONAI 0.8.1 測試資料的六類各取一張，合計七張影像。[檔案雜湊清單](../scripts/assets.sha256)與[下載驗證紀錄](../evidence/lab2/asset-verification.log)可供查核。MedNIST 教學資料由 Bradley J. Erickson 醫師與 Mayo Clinic 提供，授權為 CC BY-SA 4.0。

講義以 LoadPILOperator 與 ClassifierOperator 說明兩個核心職責。固定版本的[上游 SDK 範例](../upstream/mednist_classifier_monaideploy/mednist_classifier_monaideploy.py)還以 `result_text → text` 將分類結果送至 DICOMTextSRWriterOperator，原版實際排程三個節點。官方樣本的原版輸出為 `"AbdomenCT"`。

本作業以整合既有預訓練模型至可部署的 Application 為目標，沿用原模型權重，全程未重新訓練。七張影像中有兩張的預測符合標示類別，原版與重構版則在全部七張影像上得到相同的預測類別。7/7 一致支持重構保留了這批樣本的分類行為。輸入範圍僅涵蓋少量選定樣本，因此 2/7 的分類正確率無法推廣至整個 MedNIST 資料集，7/7 的一致性也只適用於這批輸入。MedNIST 的用途為教學用影像類型分類，無疾病診斷用途。

## 8. Lab 2：四個 Operators 的重構設計

**表 3　MedNIST Operator 介面與職責**

| Operator | 輸入 Port | 輸出 Port | 職責 |
| --- | --- | --- | --- |
| Loader | — | `image` | 讀取並驗證單張影像。 |
| Inference | `image` | `prediction` | 執行前處理及模型推論。 |
| ConfidenceCheck | `prediction` | `result` | 驗證信心分數及門檻，判定是否標記複核。 |
| ResultWriter | `result` | — | 驗證結果並將 `output.json` 寫入檔案系統。 |

![MedNIST 以 image、prediction 與 result 連接四個 Operators，最後由 ResultWriter 寫入 JSON。](figures/lab2-data-flow.svg)

*圖 4　MedNIST 重構版的資料契約與 Port Mapping*

[Application](../apps/mednist/app.py)與[Operators](../apps/mednist/operators.py)依單一職責原則拆分讀檔、推論、門檻判定與寫檔。各節點以明確的介面交換資料，能獨立測試、替換及重用。例如何時標記複核可由 ConfidenceCheck 調整，維護時無須更動模型前處理或 JSON 寫檔邏輯。

- **Loader** 驗證 JPEG 或 PNG 格式與 64×64 尺寸，送出 SDK `Image`，內含 `uint8` 灰階陣列及檔名 metadata。
- **Inference** 沿用 MONAI 的通道前置及 min-max 正規化，轉為 `float32`、形狀 `(1, 1, 64, 64)` 的張量。在所選 device 載入 TorchScript，以 `eval()` 及 `inference_mode()` 執行。計時只涵蓋 forward，CUDA 路徑在計時前後同步。
- **模型輸出** 為形狀 `(1, 6)` 的有限 logits。[模型檢查紀錄](../evidence/lab2/model-inspection.log)顯示末層為 Linear，官方影像的原始輸出含負數，總和約 −0.1114。後處理只套用一次 Softmax，取最高分並按原順序對應 AbdomenCT、BreastMRI、CXR、ChestCT、Hand、HeadCT。
- **結果契約** 由 Inference 送出檔名、類別、信心分數、模型 SHA-256 與 forward 時間。ConfidenceCheck 加入布林複核旗標。ResultWriter 驗證六欄及其型別，以同目錄暫存檔原子置換 `output.json`。

## 9. Lab 2：Confidence Check 與 JSON 輸出

Confidence Check 在分數嚴格小於門檻時將 `review_required` 設為 `true`；分數等於門檻時為 `false`。

```python
review_required = confidence < threshold
```

**表 4　官方樣本的 Confidence Check 門檻比較**

| 情境 | 信心分數 | 門檻 | 是否標記複核 |
| --- | ---: | ---: | --- |
| 預設門檻 | 19.37% | 80% | `true` |
| 調整後門檻 | 19.37% | 10% | `false` |

兩次執行使用同一影像及模型，記錄分數皆為 0.19369415938854218，並各自測量 forward 時間。80% 與 10% 用於展示判定邏輯，兩者均未經臨床驗證。`review_required` 僅為程式旗標，本作業未實作人工複核流程或臨床決策系統。見[預設門檻 JSON](../evidence/lab2/official/refactored.json)及[調整後門檻 JSON](../evidence/lab2/policy-low/refactored.json)。以下為預設門檻的六欄輸出。

```json
{
  "image": "AbdomenCT_007000.jpeg",
  "prediction": "AbdomenCT",
  "confidence": 0.19369415938854218,
  "model_version": "sha256:cf96d5f9fe661c7326cbdb8d764a730476a59ab7cb31b2a252f922546c6e5319",
  "inference_time_ms": 396.530872,
  "review_required": true
}
```

![MedNIST 本機模型推論及兩個門檻的執行紀錄。](../evidence/screenshots/lab2.png)

*圖 5　MedNIST 本機推論與兩種複核判定的執行紀錄截圖*

**表 5　七張影像的原版與重構版分類結果**

| 輸入標籤或樣本 | 兩版共同預測 | 重構版信心分數 | 符合標籤 | 複核旗標 |
| --- | --- | ---: | --- | --- |
| 官方 AbdomenCT | AbdomenCT | 0.193694 | 是 | `true` |
| AbdomenCT | AbdomenCT | 0.191234 | 是 | `true` |
| BreastMRI | AbdomenCT | 0.191212 | 否 | `true` |
| CXR | AbdomenCT | 0.217248 | 否 | `true` |
| ChestCT | Hand | 0.176133 | 否 | `true` |
| Hand | AbdomenCT | 0.210241 | 否 | `true` |
| HeadCT | AbdomenCT | 0.206403 | 否 | `true` |

表 5 的最高類別分數約介於 17.61% 與 21.72%，多張影像的分類分數偏低。Softmax 分數反映模型對六個類別的相對分配，未經校準時無法直接解讀為預測正確的機率。分類正確率比較預測與標籤，原版與重構版的一致性比較兩版的類別輸出，第 12 節則比較相同 Application 在本機與 MAP 的執行結果。完整數值見[逐張比較紀錄](../evidence/lab2/comparison.json)。

## 10. Lab 3：Simple Imaging MAP 封裝與執行

```bash
bash scripts/package_map.sh simple-baseline
bash scripts/run_map.sh simple-baseline
bash scripts/package_map.sh simple-modified
bash scripts/run_map.sh simple-modified
```

![原始碼、相依套件、YAML 及 MedNIST 模型由 Packager 封裝為 MAP，再由 Runner 在本機產出結果。](figures/lab3-map-workflow.svg)

*圖 6　WSL2 與 Docker Desktop 上的本機 MAP 封裝及執行流程*

Holoscan CLI 3.10.0 預設 CUDA 13，本作業明確指定 `--cuda 12`、`--sdk-version 3.5.0` 與 `--platform x86_64`。原版保留上游 Python 程式及 YAML，並將兩版共用的固定版號依賴加入封裝暫存目錄。修改版使用 `apps/simple_imaging/` 內的 `app.yaml`、`requirements.txt` 及 `__main__.py`。

兩個 Simple Imaging MAP 使用 CUDA 12.8.1／Ubuntu 24.04 基底，建置後以 Docker 查得下列完整 tags。

- `homework-simple-baseline-x64-workstation-dgpu-linux-amd64:1.0`
- `homework-simple-modified-x64-workstation-dgpu-linux-amd64:1.0`

以 `docker run --rm "$TAG" show` 檢視 manifest，再由 Runner 掛載相同的輸入資料。兩版皆成功產生 PNG，詳見[原版 MAP 紀錄](../evidence/lab3/simple-baseline/result.log)及[修改版 MAP 紀錄](../evidence/lab3/simple-modified/result.log)。

![Simple Imaging 原版與修改版的 MAP 執行紀錄及 PNG 核對。](../evidence/screenshots/simple-maps.png)

*圖 7　Simple Imaging 原版與修改版 MAP 的執行紀錄截圖*

## 11. Lab 3：MedNIST MAP 封裝與執行

```bash
bash scripts/package_map.sh mednist
bash scripts/run_map.sh mednist
```

以 `--models .assets/classifier.zip` 將官方模型封裝至本機 MAP。[Manifest](../evidence/lab3/mednist/manifest.log) 將模型列於 `/opt/holoscan/models/classifier`。InferenceOperator 在 `HOLOSCAN_MODEL_PATH` 目錄下尋找唯一的 `classifier.zip`，本機也支援直接指定模型檔。[封裝後 SHA-256](../evidence/lab3/mednist/packaged-model.log) 與官方模型檔一致，沿用原始模型權重。

實際映像 tag 為 `homework-mednist-x64-workstation-dgpu-linux-amd64:1.0`。容器採用相容的 CUDA 12 dGPU MAP 平台，以標準 Runner 啟動。CUDA wheel 建置嘗試中斷或取消後，採用已在本機驗證的 CPU wheel。Ubuntu 24.04 容器使用 Python 3.12.3 及 PyTorch 2.8.0+cpu，模型 forward 在 CPU 執行。

Runner 掛載同一張官方 AbdomenCT JPEG，使用預設門檻。[Runner 紀錄](../evidence/lab3/mednist/official.log)顯示在 CPU 載入模型、排程四個節點、寫入 `/var/holoscan/output/output.json`，並以狀態碼 0 結束。[輸出](../evidence/lab3/mednist/output.json)記錄類別 AbdomenCT，信心分數 0.19369417428970337，`review_required` 為 `true`。三個 MAP 均在本機以 WSL2 與 Docker Desktop 建置與執行，本作業未進行雲端或臨床部署。

![MedNIST Runner 使用實際映像 tag 執行，容器成功寫出 output.json 並完成本機與 MAP 比對。](../evidence/screenshots/mednist-map.png)

*圖 8　MedNIST MAP 的執行紀錄截圖*

## 12. Local vs MAP 結果比較

`scripts/compare.py` 比較每一版應用的本機與 MAP 輸出。對 Simple Imaging，先解碼 RGB PNG 並逐像素比較，再確認檔案位元組是否一致。兩版輸出皆為 512×416×3 的 `uint8` 影像，各自比較的平均絕對差均為 0.0。

**表 6　Simple Imaging 本機與 MAP 的 PNG 比較**

| Application | 差異像素數 | 最大絕對差 | PNG 位元組完全相同 |
| --- | ---: | ---: | --- |
| 原版 | 0 | 0 | 是 |
| 修改版 | 0 | 0 | 是 |

**表 7　MedNIST 官方樣本的本機與 MAP 比較**

| 比較項目 | 本機 | MAP |
| --- | --- | --- |
| 輸入檔名 | `AbdomenCT_007000.jpeg` | `AbdomenCT_007000.jpeg` |
| 預測類別 | AbdomenCT | AbdomenCT |
| 信心分數 | 0.19369415938854218 | 0.19369417428970337 |
| 複核旗標 | `true` | `true` |
| 模型 SHA-256 | 與第 9 節 JSON 相同 | 與本機完全一致 |
| 實測 forward 時間 | 396.530872 ms | 383.181399 ms |

信心分數的實測絕對差為 `1.4901161193847656e-08`，低於比較容許值 `1e-6`。此容許值涵蓋浮點運算可能出現的末位差異。兩端的檔名、SHA-256、類別與複核旗標均完全一致。約 396.53 ms 與 383.18 ms 各為一次 forward 的量測，涵蓋的樣本與次數不足以判定容器化推論通常較快。原始數據見[原版 PNG 比較](../evidence/lab3/simple-baseline/comparison.json)、[修改版 PNG 比較](../evidence/lab3/simple-modified/comparison.json)與[MedNIST 比較](../evidence/lab3/mednist/comparison.json)。

## 13. Unit、Integration 與 Deployment Tests

**表 8　既有測試執行結果**

| 測試類別 | 驗證範圍 | 通過 |
| --- | --- | ---: |
| Unit | 裁切、邊界條件、metadata、前處理、六類索引、JSON 與寫檔錯誤 | 29 |
| Integration | SDK graph、實際模型、門檻切換，以及遺失或無效輸入 | 7 |
| Deployment | 執行三個 MAP，核對 manifest 與輸出 | 3 |
| 合計 | 0 失敗、0 跳過 | **39** |

既有測試以 `python -m pytest -m unit`、`-m integration` 與 `-m deployment` 分組執行。單元測試僅以替身隔離 metadata 的 port context，並用合成 logits 與門檻值驗證邊界條件。Integration 與 Deployment 測試使用實際 SDK 執行路徑。表 8 已核對[Unit](../evidence/tests/unit.log)、[Integration](../evidence/tests/integration.log)及[Deployment](../evidence/tests/deployment.log)的既有紀錄，本次報告修訂未重新執行實驗或部署測試。

## 14. 遇到的問題與解決方法

- **SDK 函式庫載入。** Holoscan 初次載入時找不到 `libcudart.so.12`。在隔離環境安裝 CUDA Runtime wheel，並在啟動腳本補入該 wheel 與 WSL driver 的函式庫搜尋路徑。
- **模型來源驗證。** 公開教學頁所連結的 Drive 檔案有存取限制。以具存取權限的方式取得官方 notebook archive，分別核對該檔案與公開資料集的 SHA-256。
- **容器基底與 pip 相容性。** 初次建置時 Docker 無法解析 registry，重試後取得 BuildKit 與 CUDA 12 基底映像。CLI 所產生的 Dockerfile 將 pip 升至 26.3，造成 Ubuntu 24.04 launcher 發生 `ImportError`，因此在 MAP 依賴固定 pip 25.3。
- **NVIDIA runtime 檢查。** Docker Desktop 已提供 NVIDIA runtime，WSL 發行版缺少 Runner 檢查所用的 `nvidia-ctk`。從官方套件取出 CLI 放入專案的忽略目錄，即可使用既有的 Docker 設定。
- **輸入路徑與 DICOM 相依性。** Runner 3.10 的 `-i` 接受目錄，因此將單張 JPEG 複製到獨立暫存目錄並保留檔名與檔案內容。在 MAP 加入已於本機驗證的 pydicom 等相依套件，滿足 MONAI 載入時自動探索 SDK DICOM decoder 的匯入需求。

## 15. 結論與限制

Simple Imaging 示範利用 Port Mapping 保留既有 Operators 並插入新功能。MedNIST 將模型推論、門檻與結果寫入拆為可獨立驗證的節點。三個 MAP 均完成封裝及端到端的輸出比對。六個 Checkpoints 與課後作業的狀態已依[驗證矩陣](verification.md)及其所列執行紀錄核對。

**表 9　作業完成檢核**

| 檢核項目 | 要求 | 狀態 |
| --- | --- | --- |
| CP 1 | 執行官方 Simple Imaging 範例 | PASS |
| CP 2 | 修改及擴充 Simple Imaging Operators | PASS |
| CP 3 | 在本機執行 MedNIST 預訓練模型推論 | PASS |
| CP 4 | 完成四個 Operators 的資料流及重構 | PASS |
| CP 5 | 建立 Simple Imaging MAP 映像 | PASS |
| CP 6 | 執行 Simple Imaging MAP 並與本機結果比較 | PASS |
| 課後作業 | 封裝並執行 MedNIST MAP | PASS |

PNG、JSON、manifest 與測試紀錄為主要證據。執行紀錄截圖是在 WSLg X11 視窗顯示原始執行紀錄後擷取。完整資料收錄在[證據索引](../evidence/README.md)。

分類與複核旗標的觀察限於少量教學樣本。模型授權無法僅從官方 archive 確認，因此儲存庫提供下載來源與檔案雜湊，模型僅用於本機及本機 MAP。實際部署驗證範圍限於 x86_64 WSL2 與 Docker Desktop。

## 16. 參考資料

- 《20261201_MONAI_Deploy.pdf》，投影片 7、9、17–32。
- [Project MONAI Deploy App SDK 3.5.0 上游 commit](https://github.com/Project-MONAI/monai-deploy-app-sdk/tree/b37d0946c9b2d2e8d52e7a85134599e07e2079cf)
- [SDK 3.5.0 文件與範例](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/3.5.0/)
- [官方 MedNIST 預訓練範例](https://monai.readthedocs.io/projects/monai-deploy-app-sdk/en/3.5.0/notebooks/tutorials/02_mednist_app-prebuilt.html)
- [Project MONAI MedNIST 資料集](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/tag/0.8.1)（[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)）。
