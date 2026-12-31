import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "split"
OUT_DIR = BASE_DIR / "dataset"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "PurchaseStatus"
NUM_COLS = ["Age", "AnnualIncome", "NumberOfPurchases", "TimeSpentOnWebsite", "DiscountsAvailed"]
CAT_COLS = ["Gender", "ProductCategory", "LoyaltyProgram"]

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "val.csv")
test_df = pd.read_csv(SPLIT_DIR / "test.csv")

# Bước 1: Xử lý giá trị thiếu (điền median/mode lấy từ Train)
for col in NUM_COLS:
    med = train_df[col].median()
    for part in (train_df, val_df, test_df):
        part[col] = part[col].fillna(med)

for col in CAT_COLS:
    mode_val = train_df[col].mode(dropna=True).iloc[0]
    for part in (train_df, val_df, test_df):
        part[col] = part[col].fillna(mode_val)

print(
    "Thiếu còn lại (Train / Val / Test):",
    train_df.isnull().sum().sum(),
    val_df.isnull().sum().sum(),
    test_df.isnull().sum().sum(),
)

# Bước 2: Xử lý giá trị trùng trên Train
n_dup = train_df.duplicated().sum()
print(f"Số dòng trùng trên Train: {n_dup}")
train_clean = train_df.drop_duplicates(keep="first").reset_index(drop=True)
val_clean = val_df.copy()
test_clean = test_df.copy()
print(f"Kích thước Train sau khi xóa trùng: {train_clean.shape}")

# Bước 3: Xử lý ngoại lệ theo ngưỡng IQR tính trên Train
print("\nThống kê ngoại lệ trên Train (IQR):")
for col in NUM_COLS:
    Q1 = train_clean[col].quantile(0.25)
    Q3 = train_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_out = ((train_clean[col] < lower) | (train_clean[col] > upper)).sum()
    print(f"  {col:20s}: {n_out:4d} ngoại lệ | Ngưỡng [{lower:.2f}, {upper:.2f}]")

    train_clean[col] = np.clip(train_clean[col], lower, upper)
    val_clean[col] = np.clip(val_clean[col], lower, upper)
    test_clean[col] = np.clip(test_clean[col], lower, upper)

train_clean.to_csv(OUT_DIR / "train_clean.csv", index=False)
val_clean.to_csv(OUT_DIR / "val_clean.csv", index=False)
test_clean.to_csv(OUT_DIR / "test_clean.csv", index=False)

print(f"\nĐã lưu 3 file *_clean.csv tại: {OUT_DIR}")
