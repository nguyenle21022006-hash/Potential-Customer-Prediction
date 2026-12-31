import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

# ĐỌC DỮ LIỆU
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"

train = pd.read_csv(DATA_DIR / "train_fe_scaled.csv")
val = pd.read_csv(DATA_DIR / "val_fe_scaled.csv")

features = train.columns.drop("PurchaseStatus").tolist()

X_train = train[features].to_numpy(dtype=float)
y_train = train["PurchaseStatus"].to_numpy(dtype=int)

X_val = val[features].to_numpy(dtype=float)
y_val = val["PurchaseStatus"].to_numpy(dtype=int)

# KHỞI TẠO MÔ HÌNH
model = LogisticRegression(
    C=np.inf,
    solver="lbfgs",
    max_iter=1000,
    tol=1e-9
)

print("========== BẮT ĐẦU HUẤN LUYỆN ==========")
print(f"Số mẫu huấn luyện: {len(X_train)}")
print(f"Số đặc trưng: {len(features)}")
print("Số vòng lặp tối đa: 1000")

# HUẤN LUYỆN MÔ HÌNH
model.fit(X_train, y_train)

# TÍNH LOSS
y_hat_train = model.predict_proba(X_train)[:, 1]
train_loss = log_loss(y_train, y_hat_train)

# TÍNH VALIDATION LOSS
y_hat_val = model.predict_proba(X_val)[:, 1]
val_loss = log_loss(y_val, y_hat_val)

# LẤY TRỌNG SỐ VÀ BIAS
w = model.coef_[0]
b = model.intercept_[0]


test = pd.read_csv(DATA_DIR / "test_fe_scaled.csv")
X_test = test[features].to_numpy(dtype=float)
y_test = test["PurchaseStatus"].to_numpy(dtype=int)

y_hat_test = model.predict_proba(X_test)[:, 1]
y_pred_test = model.predict(X_test)

# TÍNH ĐỘ CHÍNH XÁC
test_accuracy = accuracy_score(y_test, y_pred_test)

print("\nKẾT QUẢ HUẤN LUYỆN")

print(f"Số vòng lặp tối ưu thực tế: {model.n_iter_[0]}")
print(f"Loss Train: {train_loss:.6f}")
print(f"Loss Validation: {val_loss:.6f}")

# IN TRỌNG SỐ VÀ BIAS
print("\nTRỌNG SỐ VÀ BIAS")

for i in range(len(features)):
    print(f"{features[i]}: {w[i]:.6f}")

print(f"Bias: {b:.6f}")

# IN KẾT QUẢ DỰ ĐOÁN
print("\nKẾT QUẢ DỰ ĐOÁN")

print(pd.DataFrame({
    "Nhãn thực tế": y_test,
    "Xác suất mua hàng": np.round(y_hat_test, 6),
    "Nhãn dự đoán": y_pred_test
}).to_string(index=False))

# IN KẾT QUẢ ĐÁNH GIÁ
print("\nĐÁNH GIÁ MÔ HÌNH")

print(f"Tổng số mẫu kiểm tra: {len(y_test)}")
print(f"Số mẫu dự đoán đúng: {np.sum(y_pred_test == y_test)}")
print(f"Số mẫu dự đoán sai: {np.sum(y_pred_test != y_test)}")
print(f"Độ chính xác: {test_accuracy:.2%}")