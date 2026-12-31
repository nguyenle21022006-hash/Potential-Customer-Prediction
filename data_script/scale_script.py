import sys
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"

TARGET = "PurchaseStatus"

train_df = pd.read_csv(DATA_DIR / "train_encoded.csv")
val_df = pd.read_csv(DATA_DIR / "val_encoded.csv")
test_df = pd.read_csv(DATA_DIR / "test_encoded.csv")

feature_cols = [c for c in train_df.columns if c != TARGET]

# Bước 5.1: Chuẩn hóa dữ liệu bằng StandardScaler (fit trên Train)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(train_df[feature_cols])
X_val_scaled = scaler.transform(val_df[feature_cols])
X_test_scaled = scaler.transform(test_df[feature_cols])

for X_arr, y_part, name in [
    (X_train_scaled, train_df[TARGET], "train_scaled.csv"),
    (X_val_scaled, val_df[TARGET], "val_scaled.csv"),
    (X_test_scaled, test_df[TARGET], "test_scaled.csv"),
]:
    out = pd.DataFrame(X_arr, columns=feature_cols)
    out[TARGET] = y_part.to_numpy()
    out.to_csv(DATA_DIR / name, index=False)

print(f"Đã chuẩn hóa StandardScaler ({len(feature_cols)} đặc trưng)")
print(f"Mean Train ~ {X_train_scaled.mean():.4f} | Std Train ~ {X_train_scaled.std():.4f}")
print(f"Đã lưu 3 file *_scaled.csv tại: {DATA_DIR}")
