import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "raw" / "customer_purchase_data.csv"
OUT_DIR = BASE_DIR / "split"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "PurchaseStatus"

df = pd.read_csv(DATA_PATH)

# chia 70% train, 15% val, 15% test (giữ tỷ lệ nhãn bằng stratify)
train_df, temp_df = train_test_split(
    df, test_size=0.30, random_state=42, stratify=df[TARGET]
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=42, stratify=temp_df[TARGET]
)

train_df.to_csv(OUT_DIR / "train.csv", index=False)
val_df.to_csv(OUT_DIR / "val.csv", index=False)
test_df.to_csv(OUT_DIR / "test.csv", index=False)

print(f"Tổng số mẫu: {len(df)}")
for name, part in [("Train (70%)", train_df), ("Val   (15%)", val_df), ("Test  (15%)", test_df)]:
    rate = part[TARGET].mean() * 100
    print(f"Tập {name}: {len(part):4d} mẫu | Tỷ lệ {TARGET}=1: {rate:.2f}%")

print(f"\nĐã lưu 3 file tại: {OUT_DIR}")
