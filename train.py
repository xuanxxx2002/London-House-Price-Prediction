# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
import keras_tuner as kt
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# === 讀取資料 ===
train = pd.read_csv('/kaggle/input/london-house-price-prediction-advanced-techniques/train.csv')
test = pd.read_csv('/kaggle/input/london-house-price-prediction-advanced-techniques/test.csv')
submission = pd.read_csv('/kaggle/input/london-house-price-prediction-advanced-techniques/sample_submission.csv')

print(train.shape, test.shape)

# === 檢查缺失值 ===
print("🔍 Missing values before imputation:")
print(train.isnull().sum()[train.isnull().sum() > 0])

# === 分開數值與類別欄位 ===
numeric_cols = train.select_dtypes(include=['int64', 'float64']).columns.drop('price', errors='ignore')
categorical_cols = train.select_dtypes(include='object').columns

# --- 更精確的缺失值補法 ---
# 1️⃣ 類別型用眾數補
for col in categorical_cols:
    mode_value = train[col].mode()[0]
    train[col] = train[col].fillna(mode_value)
    test[col] = test[col].fillna(mode_value)

# 2️⃣ 數值型用 KNNImputer 補
imputer = KNNImputer(n_neighbors=5)
train[numeric_cols] = imputer.fit_transform(train[numeric_cols])
test[numeric_cols] = imputer.transform(test[numeric_cols])

print("✅ Missing values after imputation:")
print(train.isnull().sum().sum(), "remaining missing values")

# === Label Encoding 類別欄位 ===
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col].astype(str))
    test[col] = test[col].map(lambda s: le.transform([s])[0] if s in le.classes_ else -1)
    encoders[col] = le

# === 新增交互特徵 ===
if all(x in train.columns for x in ['floorAreaSqM', 'bedrooms', 'bathrooms', 'livingRooms']):
    train['area_per_bedroom'] = train['floorAreaSqM'] / (train['bedrooms'] + 1)
    train['area_per_bathroom'] = train['floorAreaSqM'] / (train['bathrooms'] + 1)
    train['room_interaction'] = train['bedrooms'] * train['livingRooms']

    test['area_per_bedroom'] = test['floorAreaSqM'] / (test['bedrooms'] + 1)
    test['area_per_bathroom'] = test['floorAreaSqM'] / (test['bathrooms'] + 1)
    test['room_interaction'] = test['bedrooms'] * test['livingRooms']

print("✅ Added interaction features:", ['area_per_bedroom', 'area_per_bathroom', 'room_interaction'])

# === 分開特徵與標籤 ===
X = train.drop(columns=['price'])
y = train['price']

# === 分割資料 ===
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

# === 標準化 ===
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
test_scaled = scaler.transform(test)

# === 建立模型生成函數 ===
def build_model(hp):
    model = keras.Sequential()
    for i in range(hp.Int('num_layers', 2, 4)):  # 2~4層最佳化
        model.add(layers.Dense(
            units=hp.Int(f'units_{i}', 64, 512, step=64),
            activation='relu'
        ))
        if hp.Boolean(f'use_batchnorm_{i}', default=True):
            model.add(layers.BatchNormalization())
        model.add(layers.Dropout(hp.Float(f'dropout_{i}', 0.1, 0.5, step=0.1)))

    model.add(layers.Dense(1))
    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=hp.Float('lr', 1e-4, 1e-2, sampling='log')
        ),
        loss='mae',
        metrics=['mae']
    )
    return model

# === 超參數搜尋 ===
tuner = kt.RandomSearch(
    build_model,
    objective='val_mae',
    max_trials=20,
    executions_per_trial=1,
    directory='my_tuner',
    project_name='house_price_nn_v2'
)

tuner.search(X_train, y_train,
             validation_data=(X_val, y_val),
             epochs=50,
             batch_size=128,
             verbose=1)

# === 最佳模型 ===
best_hp = tuner.get_best_hyperparameters(1)[0]
print("✅ Best hyperparameters found:")
for k, v in best_hp.values.items():
    print(f"  {k}: {v}")

# === 最終訓練 ===
model = tuner.hypermodel.build(best_hp)
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=350,
    batch_size=128,
    verbose=1
)

# === 評估 ===
val_loss, val_mae = model.evaluate(X_val, y_val, verbose=0)
print(f"🌟 Final Validation MAE: {val_mae:.4f}")

# === 視覺化 ===
plt.plot(history.history['mae'], label='Train MAE')
plt.plot(history.history['val_mae'], label='Val MAE')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.title('Optimized Model Training Curve')
plt.legend()
plt.show()

# === 輸出結果 ===
preds = model.predict(test_scaled)
submission['price'] = preds
submission.to_csv('/kaggle/working/submission.csv', index=False)
print("📁 Submission file saved: /kaggle/working/submission.csv")