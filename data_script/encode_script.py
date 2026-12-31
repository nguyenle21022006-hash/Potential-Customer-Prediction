import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"

TARGET = "PurchaseStatus"
ONEHOT_COLS = ["ProductCategory"]

train_df = pd.read_csv(DATA_DIR / "train_clean.csv")
val_df = pd.read_csv(DATA_DIR / "val_clean.csv")
test_df = pd.read_csv(DATA_DIR / "test_clean.csv")

# Bước 4: One-Hot Encoding cho ProductCategory (Gender và LoyaltyProgram đã là nhị phân 0/1)
X_train = pd.get_dummies(train_df.drop(columns=[TARGET]), columns=ONEHOT_COLS, dtype=int)
feature_cols = X_train.columns.tolist()

X_val = pd.get_dummies(val_df.drop(columns=[TARGET]), columns=ONEHOT_COLS, dtype=int).reindex(
    columns=feature_cols, fill_value=0
)
X_test = pd.get_dummies(test_df.drop(columns=[TARGET]), columns=ONEHOT_COLS, dtype=int).reindex(
    columns=feature_cols, fill_value=0
)

for X_part, y_part, name in [
    (X_train, train_df[TARGET], "train_encoded.csv"),
    (X_val, val_df[TARGET], "val_encoded.csv"),
    (X_test, test_df[TARGET], "test_encoded.csv"),
]:
    out = X_part.copy()
    out[TARGET] = y_part.to_numpy()
    out.to_csv(DATA_DIR / name, index=False)

print(f"Số đặc trưng sau mã hóa: {len(feature_cols)}")
print("Danh sách cột:", feature_cols)
print(f"Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")
print(f"Đã lưu 3 file *_encoded.csv tại: {DATA_DIR}")
