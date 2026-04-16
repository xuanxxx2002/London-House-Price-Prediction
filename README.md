# 倫敦房價預測：進階技術

Kaggle 競賽 — 利用房屋特徵、能源評級、地理位置與歷史成交資料，預測倫敦房屋售價。

## 競賽簡介

**平台：** [Kaggle](https://kaggle.com/competitions/london-house-price-prediction-advanced-techniques)  
**評估指標：** 平均絕對誤差（MAE）

### 問題描述

給定一組倫敦住宅物件資料集，建立迴歸模型預測每棟房屋的未來售價。資料集包含以下資訊：

- 房屋屬性：臥室數、浴室數、客廳數、室內面積（平方公尺）、房產類型
- 地理位置：座標與區域資訊
- 房屋能源評級
- 時間資料：成交年月（用於捕捉市場趨勢）

模型須妥善處理缺失值、異常值與時間/季節性趨勢，以提升預測準確度。

## 解題方法

### 資料前處理

- **類別型特徵：** 缺失值以眾數填補，並使用 `LabelEncoder` 進行編碼
- **數值型特徵：** 缺失值使用 `KNNImputer`（k=5）進行插補
- **特徵縮放：** 在切分訓練/驗證集後，套用 `StandardScaler` 進行標準化

### 特徵工程

新增三個交互特徵，以捕捉複合性關聯：

| 特徵名稱 | 計算方式 |
|---|---|
| `area_per_bedroom` | `floorAreaSqM / (bedrooms + 1)` |
| `area_per_bathroom` | `floorAreaSqM / (bathrooms + 1)` |
| `room_interaction` | `bedrooms × livingRooms` |

### 模型架構

使用 TensorFlow/Keras 建立全連接神經網路，並透過 **Keras Tuner（RandomSearch）** 進行超參數搜尋：

- **層數：** 2～4 層 Dense 層
- **每層神經元數：** 64～512（步距 64）
- **正規化：** BatchNormalization + Dropout（0.1～0.5）
- **優化器：** Adam，學習率搜尋範圍為 `[1e-4, 1e-2]`（對數尺度）
- **損失函數：** MAE
- **搜尋次數：** 20 次隨機搜尋，最終模型訓練 350 個 epoch

## 檔案說明

| 檔案 | 說明 |
|---|---|
| `train.py` | 完整訓練流程：資料前處理、特徵工程、超參數搜尋與預測輸出 |
| `submission.csv` | 提交至 Kaggle 的最終預測結果 |

## 相依套件

```
tensorflow
keras-tuner
scikit-learn
pandas
numpy
matplotlib
```

## 執行方式

本程式碼設計於 **Kaggle Notebook** 環境中執行，輸入資料預期路徑如下：

```
/kaggle/input/london-house-price-prediction-advanced-techniques/
├── train.csv
├── test.csv
└── sample_submission.csv
```

在 Kaggle Kernel 中執行 Notebook 或直接執行 `train.py`，預測結果將儲存至 `/kaggle/working/submission.csv`。

## 成績
- 此題模型的預測誤差低於 200000 時，才可判定其為一個表現良好的模型。
![image](https://github.com/xuanxxx2002/London-House-Price-Prediction/blob/main/image/image.png)
