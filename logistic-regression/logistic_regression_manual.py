import numpy as np
import pandas as pd

TARGET = "PurchaseStatus"


def load_data(data_dir, suffix):
    # ĐỌC DỮ LIỆU
    train = pd.read_csv(data_dir / f"train_{suffix}.csv")
    val = pd.read_csv(data_dir / f"val_{suffix}.csv")
    test = pd.read_csv(data_dir / f"test_{suffix}.csv")

    features = train.columns.drop(TARGET).tolist()
    if set(val.columns.drop(TARGET)) != set(features):
        raise ValueError("Đặc trưng tập Validation không khớp tập Train.")
    if set(test.columns.drop(TARGET)) != set(features):
        raise ValueError("Đặc trưng tập Test không khớp tập Train.")

    X_train = train[features].to_numpy(dtype=float)
    y_train = train[TARGET].to_numpy(dtype=float)

    X_val = val[features].to_numpy(dtype=float)
    y_val = val[TARGET].to_numpy(dtype=float)

    X_test = test[features].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=float)

    # KIỂM TRA DỮ LIỆU
    for name, X_check, y_check in (
        ("Train", X_train, y_train),
        ("Validation", X_val, y_val),
        ("Test", X_test, y_test),
    ):
        if len(X_check) == 0 or not np.isfinite(X_check).all() or not np.isin(y_check, [0, 1]).all():
            raise ValueError(f"Tập {name} có dữ liệu không hợp lệ.")
        if len(np.unique(y_check)) != 2:
            raise ValueError(f"Tập {name} phải có đủ hai lớp 0 và 1.")

    data = {
        "train": (X_train, y_train.astype(int)),
        "val": (X_val, y_val.astype(int)),
        "test": (X_test, y_test.astype(int)),
    }
    return data, features


def train_manual(data, features, learning_rate=0.1, epochs=1000, use_best=True, progress=None):
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]

    # KHAI BÁO THAM SỐ
    m, n = X_train.shape
    if epochs < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Epoch phải >= 1 và Learning rate phải hữu hạn, lớn hơn 0.")

    # BƯỚC 1: KHỞI TẠO w, b
    w = np.zeros(n)
    b = 0.0

    best_val_loss = float("inf")
    best_epoch = 0
    best_w = w.copy()
    best_b = b
    best_y_hat_val = None
    history = []
    traces = []

    for epoch in range(1, epochs + 1):
        # LƯU w, b TRƯỚC CẬP NHẬT
        old_w = w.copy()
        old_b = b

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

        # BƯỚC 6: TÍNH VALIDATION LOSS VỚI w, b TỪ BƯỚC 5
        z_val = X_val @ w + b

        y_hat_val = 1 / (
            1 + np.exp(-np.clip(z_val, -500, 500))
        )

        p_val = np.clip(y_hat_val, 1e-15, 1 - 1e-15)

        val_loss = -np.mean(
            y_val * np.log(p_val) +
            (1 - y_val) * np.log(1 - p_val)
        )

        if not np.isfinite(loss) or not np.isfinite(val_loss):
            raise ValueError("Loss không hữu hạn. Hãy kiểm tra dữ liệu và Learning rate.")

        # LƯU w, b TỐT NHẤT
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_w = w.copy()
            best_b = b
            best_y_hat_val = y_hat_val.copy()

        # LƯU KẾT QUẢ TỪNG EPOCH
        history.append((epoch, float(loss), float(val_loss)))
        traces.append({
            "old_w": old_w, "old_b": float(old_b),
            "z0": float(z[0]), "p0": float(y_hat[0]),
            "loss": float(loss), "dw": dw.copy(), "db": float(db),
            "new_w": w.copy(), "new_b": float(b),
            "zv0": float(z_val[0]), "pv0": float(y_hat_val[0]),
            "val_loss": float(val_loss),
        })

        if progress is not None:
            progress(epoch, epochs, float(loss), float(val_loss))

    # CHỌN w, b SAU KHI CHẠY ĐỦ EPOCH
    if use_best:
        w = best_w
        b = best_b

        val_loss = best_val_loss
        y_hat_val = best_y_hat_val

    selected_epoch = best_epoch if use_best else epochs

    # KẾT QUẢ HUẤN LUYỆN
    result = {
        "mode": "manual",
        "features": features,
        "w": w,
        "b": float(b),
        "history": np.asarray(history),
        "traces": traces,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "selected_epoch": selected_epoch,
        "learning_rate": learning_rate,
        "use_best": use_best,
        "train_x0": X_train[0].copy(),
        "train_y0": int(y_train[0]),
        "val_x0": X_val[0].copy(),
        "val_y0": int(y_val[0]),
    }

    # TÍNH VALIDATION ACCURACY TỪ XÁC SUẤT ĐÃ LƯU
    y_pred_val = (y_hat_val >= 0.5).astype(int)
    val_accuracy = np.mean(y_pred_val == y_val)

    result["val"] = {
        "loss": float(val_loss),
        "accuracy": float(val_accuracy),
        "correct": int(np.sum(y_pred_val == y_val)),
        "n": len(y_val),
        "actual": y_val,
        "probability": y_hat_val,
        "predicted": y_pred_val,
    }

    # BƯỚC 7: ĐÁNH GIÁ TẬP TEST
    X_test, y_test = data["test"]

    z_test = X_test @ w + b
    y_hat_test = 1 / (1 + np.exp(-np.clip(z_test, -500, 500)))

    y_pred_test = (y_hat_test >= 0.5).astype(int)

    p_test = np.clip(y_hat_test, 1e-15, 1 - 1e-15)
    test_loss = -np.mean(
        y_test * np.log(p_test) +
        (1 - y_test) * np.log(1 - p_test)
    )

    test_accuracy = np.mean(y_pred_test == y_test)
    test_correct = np.sum(y_pred_test == y_test)

    # KẾT QUẢ DỰ ĐOÁN
    predictions = pd.DataFrame({
        "Nhãn thực tế": y_test,
        "Xác suất mua hàng": np.round(y_hat_test, 6),
        "Nhãn dự đoán": y_pred_test,
        "Dự đoán đúng": y_pred_test == y_test,
    })

    # ĐÁNH GIÁ MÔ HÌNH
    result["test"] = {
        "Kết quả dự đoán": predictions,
        "Tổng số mẫu kiểm tra": len(y_test),
        "Số mẫu dự đoán đúng": int(test_correct),
        "Số mẫu dự đoán sai": int(np.sum(y_pred_test != y_test)),
        "Độ chính xác": float(test_accuracy),
        "Loss Test": float(test_loss),
    }

    return result
