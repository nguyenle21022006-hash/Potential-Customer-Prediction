import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"

TARGET = "PurchaseStatus"
P_THRESHOLD = 0.05

train_df = pd.read_csv(DATA_DIR / "train_encoded.csv")
val_df = pd.read_csv(DATA_DIR / "val_encoded.csv")
test_df = pd.read_csv(DATA_DIR / "test_encoded.csv")


# 4.1. Biến đổi và tạo đặc trưng mới
def add_engineered_features(df):
    df_fe = df.copy()
    df_fe["EngagementScore"] = df_fe["TimeSpentOnWebsite"] * df_fe["NumberOfPurchases"]
    df_fe["Loyalty_x_Discount"] = df_fe["LoyaltyProgram"] * df_fe["DiscountsAvailed"]
    df_fe["Income_x_Time"] = (df_fe["AnnualIncome"] / 10000.0) * df_fe["TimeSpentOnWebsite"]
    df_fe["IncomePerAge"] = df_fe["AnnualIncome"] / df_fe["Age"]
    return df_fe


X_train_fe = add_engineered_features(train_df.drop(columns=[TARGET]))
X_val_fe = add_engineered_features(val_df.drop(columns=[TARGET]))
X_test_fe = add_engineered_features(test_df.drop(columns=[TARGET]))

y_train = train_df[TARGET]
y_val = val_df[TARGET]
y_test = test_df[TARGET]

print(f"Số đặc trưng sau khi tạo mới: {X_train_fe.shape[1]}")


# 4.2. Lựa chọn đặc trưng bằng ANOVA F-score (tính trên Train)
all_cols = X_train_fe.columns.tolist()
f_scores, p_values = f_classif(X_train_fe, y_train)

anova_df = pd.DataFrame({
    "Feature": all_cols,
    "F_score": f_scores,
    "p_value": p_values,
}).sort_values("F_score", ascending=False)

print("\nBảng xếp hạng ANOVA F-score trên tập Train:")
print(anova_df.round(4).to_string(index=False))

selected_cols = anova_df.loc[anova_df["p_value"] < P_THRESHOLD, "Feature"].tolist()
dropped_cols = [c for c in all_cols if c not in selected_cols]

print(f"\nGiữ lại {len(selected_cols)} đặc trưng (p < {P_THRESHOLD}): {selected_cols}")
print(f"Loại bỏ {len(dropped_cols)} đặc trưng nhiễu: {dropped_cols}")

X_train_sel = X_train_fe[selected_cols]
X_val_sel = X_val_fe[selected_cols]
X_test_sel = X_test_fe[selected_cols]

# Lưu bản chưa scale (dùng cho Random Forest)
for X_part, y_part, name in [
    (X_train_sel, y_train, "train_fe.csv"),
    (X_val_sel, y_val, "val_fe.csv"),
    (X_test_sel, y_test, "test_fe.csv"),
]:
    out = X_part.copy()
    out[TARGET] = y_part.to_numpy()
    out.to_csv(DATA_DIR / name, index=False)

# Chuẩn hóa StandardScaler fit trên Train (dùng cho KNN và Logistic Regression)
scaler = StandardScaler()
X_train_fe_scaled = scaler.fit_transform(X_train_sel)
X_val_fe_scaled = scaler.transform(X_val_sel)
X_test_fe_scaled = scaler.transform(X_test_sel)

for X_arr, y_part, name in [
    (X_train_fe_scaled, y_train, "train_fe_scaled.csv"),
    (X_val_fe_scaled, y_val, "val_fe_scaled.csv"),
    (X_test_fe_scaled, y_test, "test_fe_scaled.csv"),
]:
    out = pd.DataFrame(X_arr, columns=selected_cols)
    out[TARGET] = y_part.to_numpy()
    out.to_csv(DATA_DIR / name, index=False)

print(f"\nĐã lưu 6 file *_fe.csv và *_fe_scaled.csv tại: {DATA_DIR}")
