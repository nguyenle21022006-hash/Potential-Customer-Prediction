import numpy as np
import pandas as pd
from pathlib import Path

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

# KHAI BÁO THAM SỐ
m, n = X_train.shape
learning_rate = 0.1
epochs = 1000

# BƯỚC 1: KHỞI TẠO w, b
w = np.zeros(n)
b = 0.0

best_val_loss = float("inf")
best_epoch = 0
best_w = w.copy()
best_b = b

print("BẮT ĐẦU HUẤN LUYỆN ")
print(f"Số mẫu huấn luyện: {m}")
print(f"Số đặc trưng: {n}")
print(f"Learning rate: {learning_rate}")
print(f"Số epoch: {epochs}")
print()

for epoch in range(1, epochs + 1):

    # BƯỚC 2: TÍNH XÁC SUẤT DỰ ĐOÁN
    z = X_train @ w + b
    y_hat = 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    # BƯỚC 3: TÍNH LOSS
    p = np.clip(y_hat, 1e-15, 1 - 1e-15)

    loss = -np.mean(
        y_train * np.log(p) +
        (1 - y_train) * np.log(1 - p)
    )

    # BƯỚC 4: TÍNH ĐẠO HÀM LOSS THEO w VÀ b
    error = y_hat - y_train

    dw = X_train.T @ error / m
    db = np.mean(error)

    # BƯỚC 5: CẬP NHẬT w, b
    w = w - learning_rate * dw
    b = b - learning_rate * db

    # BƯỚC 6: TÍNH VALIDATION LOSS
    z_val = X_val @ w + b

    y_hat_val = 1 / (
        1 + np.exp(-np.clip(z_val, -500, 500))
    )

    p_val = np.clip(y_hat_val, 1e-15, 1 - 1e-15)

    val_loss = -np.mean(
        y_val * np.log(p_val) +
        (1 - y_val) * np.log(1 - p_val)
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        best_w = w.copy()
        best_b = b

    if epoch == 1 or epoch % 50 == 0:
        print(
            f"Epoch {epoch:4d} | "
            f"Loss Train : {loss:.6f} | "
            f"Loss Validation: {val_loss:.6f}"
        )

w = best_w
b = best_b


test = pd.read_csv(DATA_DIR / "test_fe_scaled.csv")
X_test = test[features].to_numpy(dtype=float)
y_test = test["PurchaseStatus"].to_numpy(dtype=int)

z_test = X_test @ w + b

y_hat_test = 1 / (
    1 + np.exp(-np.clip(z_test, -500, 500))
)

y_pred_test = (y_hat_test >= 0.5).astype(int)
test_accuracy = np.mean(y_pred_test == y_test)

print("\nKẾT QUẢ HUẤN LUYỆN ")

print(f"Tổng số epoch đã chạy: {epoch}")
print(f"Epoch tốt nhất: {best_epoch}")
print(f"Loss Validation thấp nhất: {best_val_loss:.6f}")

print("\nTRỌNG SỐ TỐT NHẤT")

for i in range(n):
    print(f"{features[i]}: {w[i]:.6f}")

print(f"Bias: {b:.6f}")


print("\nKẾT QUẢ DỰ ĐOÁN")

print(pd.DataFrame({
    "Nhãn thực tế": y_test,
    "Xác suất mua hàng": np.round(y_hat_test, 6),
    "Nhãn dự đoán": y_pred_test,
    "Dự đoán đúng": y_pred_test == y_test
}).to_string(index=False))


print("\nĐÁNH GIÁ MÔ HÌNH")

print(f"Tổng số mẫu kiểm tra: {len(y_test)}")
print(f"Số mẫu dự đoán đúng: {np.sum(y_pred_test == y_test)}")
print(f"Số mẫu dự đoán sai: {np.sum(y_pred_test != y_test)}")
print(f"Độ chính xác: {test_accuracy:.2%}")