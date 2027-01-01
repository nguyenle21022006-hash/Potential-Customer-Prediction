import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from logistic_regression_manual import DATASETS, bce_loss, sigmoid


# KHAI BÁO THAM SỐ
DATA_DIR = Path(__file__).resolve().parent.parent / "dataset"
LEARNING_RATE = 0.1
EPOCHS = 1000
BATCH_SIZE = 32
PATIENCE = 200
SEED = 42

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
        if (
            len(X_check) == 0
            or not np.isfinite(X_check).all()
            or not np.isin(y_check, [0, 1]).all()
        ):
            raise ValueError(f"Tập {name} có dữ liệu không hợp lệ.")

        if len(np.unique(y_check)) != 2:
            raise ValueError(f"Tập {name} phải có đủ hai lớp 0 và 1.")

    data = {
        "train": (X_train, y_train.astype(int)),
        "val": (X_val, y_val.astype(int)),
        "test": (X_test, y_test.astype(int)),
    }

    return data, features


def train_minibatch(
    data,
    learning_rate=LEARNING_RATE,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    patience=PATIENCE,
    seed=SEED,
    early_stopping=True,
    progress=True,
    shuffle=True
):
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]

    m, n = X_train.shape

    if (
        epochs < 1
        or batch_size < 1
        or patience < 1
        or not np.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError(
            "Epochs, Batch size, Patience và Learning rate phải lớn hơn 0."
        )

    rng = np.random.default_rng(seed)

    # BƯỚC 1: KHỞI TẠO w, b
    w = np.zeros(n)
    b = 0.0

    best_w = w.copy()
    best_b = b
    best_val_loss = float("inf")
    best_epoch = 0
    best_y_hat_val = None

    epochs_without_improvement = 0
    updates = 0
    history = []

    for epoch in range(1, epochs + 1):

        # XÁO TRỘN DỮ LIỆU VÀ CHIA MINI-BATCH
        indices = rng.permutation(m) if shuffle else np.arange(m)

        total_loss = 0.0

        for start in range(0, m, batch_size):

            batch_indices = indices[start:start + batch_size]

            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]

            m_batch = len(y_batch)

            # BƯỚC 2: TÍNH XÁC SUẤT DỰ ĐOÁN
            z = X_batch @ w + b

            y_hat = 1 / (
                1 + np.exp(-np.clip(z, -500, 500))
            )

            # BƯỚC 3: TÍNH LOSS CỦA BATCH
            p = np.clip(y_hat, 1e-15, 1 - 1e-15)

            loss = -np.mean(
                y_batch * np.log(p) +
                (1 - y_batch) * np.log(1 - p)
            )

            total_loss += loss * m_batch

            # BƯỚC 4: TÍNH ĐẠO HÀM LOSS THEO w VÀ b
            error = y_hat - y_batch

            dw = X_batch.T @ error / m_batch
            db = np.mean(error)

            # BƯỚC 5: CẬP NHẬT w, b SAU MỖI BATCH
            w = w - learning_rate * dw
            b = b - learning_rate * db

            updates += 1

        # LOSS TRAIN TRUNG BÌNH CỦA CÁC BATCH
        loss_train = total_loss / m

        # BƯỚC 6: TÍNH VALIDATION LOSS SAU TOÀN BỘ BATCH
        z_val = X_val @ w + b

        y_hat_val = 1 / (
            1 + np.exp(-np.clip(z_val, -500, 500))
        )

        p_val = np.clip(y_hat_val, 1e-15, 1 - 1e-15)

        val_loss = -np.mean(
            y_val * np.log(p_val) +
            (1 - y_val) * np.log(1 - p_val)
        )

        if not np.isfinite(loss_train) or not np.isfinite(val_loss):
            raise ValueError(
                "Loss không hữu hạn. Hãy kiểm tra Learning rate."
            )

        history.append(
            (epoch, float(loss_train), float(val_loss))
        )

        # LƯU w, b TỐT NHẤT
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch

            best_w = w.copy()
            best_b = b

            best_y_hat_val = y_hat_val.copy()

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if progress and (
            epoch == 1 or epoch % 50 == 0 or epoch == epochs
        ):
            print(
                f"Epoch {epoch:4d} | "
                f"Loss Train (TB batch): {loss_train:.6f} | "
                f"Loss Validation: {val_loss:.6f}"
            )

        # EARLY STOPPING
        if early_stopping and epochs_without_improvement >= patience:

            if progress:
                print(f"Early Stopping tại epoch {epoch}")

            break

    # SỬ DỤNG w, b TỐT NHẤT
    w = best_w
    b = best_b

    val_accuracy = np.mean(
        (best_y_hat_val >= 0.5).astype(int) == y_val
    )

    # BƯỚC 7: ĐÁNH GIÁ TẬP TEST
    X_test, y_test = data["test"]

    z_test = X_test @ w + b

    y_hat_test = 1 / (
        1 + np.exp(-np.clip(z_test, -500, 500))
    )

    y_pred_test = (y_hat_test >= 0.5).astype(int)

    p_test = np.clip(y_hat_test, 1e-15, 1 - 1e-15)

    test_loss = -np.mean(
        y_test * np.log(p_test) +
        (1 - y_test) * np.log(1 - p_test)
    )

    test_accuracy = np.mean(y_pred_test == y_test)

    # KẾT QUẢ DỰ ĐOÁN
    predictions = pd.DataFrame({
        "Nhãn thực tế": y_test,
        "Xác suất mua hàng": np.round(y_hat_test, 6),
        "Nhãn dự đoán": y_pred_test,
        "Dự đoán đúng": y_pred_test == y_test
    })

    # ĐÁNH GIÁ MÔ HÌNH
    return {
        "epochs": epoch,
        "updates": updates,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),

        "val": {
            "loss": float(best_val_loss),
            "accuracy": float(val_accuracy)
        },

        "w": w,
        "b": float(b),
        "history": np.asarray(history),

        "test": {
            "Kết quả dự đoán": predictions,
            "Tổng số mẫu kiểm tra": len(y_test),
            "Số mẫu dự đoán đúng": int(
                np.sum(y_pred_test == y_test)
            ),
            "Số mẫu dự đoán sai": int(
                np.sum(y_pred_test != y_test)
            ),
            "Độ chính xác": float(test_accuracy),
            "Loss Test": float(test_loss)
        }
    }


def fit_and_validate_minibatch(
    data,
    features,
    dataset_key,
    learning_rate=LEARNING_RATE,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    patience=PATIENCE,
    seed=SEED,
    early_stopping=True,
    n_demo=3,
):
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    m, n = X_train.shape

    if (
        epochs < 1
        or batch_size < 1
        or patience < 1
        or not np.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Epochs, Batch size, Patience và Learning rate phải lớn hơn 0.")

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    w = np.zeros(n)
    b = 0.0
    best_w = w.copy()
    best_b = b
    best_val_loss = float("inf")
    best_epoch = 1
    best_z_val = None
    best_y_hat_val = None

    epochs_without_improvement = 0
    updates = 0
    early_stopped = False
    history = []
    epoch1_trace = None

    for epoch in range(1, epochs + 1):
        old_w, old_b = w.copy(), b
        indices = rng.permutation(m)
        total_loss = 0.0

        for start in range(0, m, batch_size):
            batch_idx = indices[start:start + batch_size]
            X_b = X_train[batch_idx]
            y_b = y_train[batch_idx]
            m_b = len(y_b)

            z = X_b @ w + b
            y_hat = sigmoid(z)
            total_loss += bce_loss(y_b, y_hat) * m_b

            err = y_hat - y_b
            dw = (X_b.T @ err) / m_b
            db = float(np.mean(err))
            w = w - learning_rate * dw
            b = b - learning_rate * db
            updates += 1

        loss_train = total_loss / m
        z_val = X_val @ w + b
        y_hat_val = sigmoid(z_val)
        val_loss = bce_loss(y_val, y_hat_val)

        if epoch == 1:
            epoch1_trace = {
                "old_w": old_w,
                "old_b": float(old_b),
                "loss": float(loss_train),
                "db": float(b - old_b),
                "new_w": w.copy(),
                "new_b": float(b),
                "val_loss": float(val_loss),
            }

        history.append((epoch, float(loss_train), float(val_loss)))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_w = w.copy()
            best_b = float(b)
            best_z_val = z_val.copy()
            best_y_hat_val = y_hat_val.copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if early_stopping and epochs_without_improvement >= patience:
            early_stopped = True
            break

    train_ms = (time.perf_counter() - t0) * 1000
    y_pred_val = (best_y_hat_val >= 0.5).astype(int)
    val_acc = accuracy_score(y_val, y_pred_val) * 100

    demo_traces = []
    for i in range(min(n_demo, len(X_val))):
        demo_traces.append({
            "val_idx": i,
            "x": X_val[i].copy(),
            "contribs": X_val[i] * best_w,
            "z": float(best_z_val[i]),
            "prob_1": float(best_y_hat_val[i]),
            "pred": int(y_pred_val[i]),
            "actual": int(y_val[i]),
        })

    return {
        "mode": "minibatch",
        "mode_name": "Logistic Mini-batch + ES",
        "dataset_key": dataset_key,
        "dataset_label": DATASETS[dataset_key][0],
        "data": data,
        "features": features,
        "w": best_w,
        "b": best_b,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "batch_size": batch_size,
        "patience": patience,
        "epochs_run": epoch,
        "updates": updates,
        "early_stopped": early_stopped,
        "best_epoch": best_epoch,
        "train_loss": float(history[best_epoch - 1][1]),
        "val_loss": float(best_val_loss),
        "val_acc": float(val_acc),
        "val_z": best_z_val,
        "val_prob": best_y_hat_val,
        "val_pred": y_pred_val,
        "history": np.asarray(history),
        "epoch1_trace": epoch1_trace,
        "demo_traces": demo_traces,
        "train_ms": train_ms,
        "model": None,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-dir", type=Path, default=DATA_DIR
    )

    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE
    )

    parser.add_argument(
        "--patience", type=int, default=PATIENCE
    )

    parser.add_argument(
        "--learning-rate", type=float, default=LEARNING_RATE
    )

    parser.add_argument(
        "--epochs", type=int, default=EPOCHS
    )

    parser.add_argument(
        "--seed", type=int, default=SEED
    )

    parser.add_argument(
        "--check-full",
        action="store_true",
        help="Chạy thêm Mini-batch không Early Stopping."
    )

    args = parser.parse_args()

    data, features = load_data(
        args.dataset_dir, "fe_scaled"
    )

    print(f"Số mẫu Train: {len(data['train'][0])}")
    print(f"Số mẫu Validation: {len(data['val'][0])}")
    print(f"Số mẫu Test: {len(data['test'][0])}")

    print(
        f"Learning rate: {args.learning_rate} | "
        f"Batch size: {args.batch_size} | "
        f"Patience: {args.patience} | "
        f"Seed: {args.seed}"
    )

    # HUẤN LUYỆN FULL-BATCH
    print("\nHUẤN LUYỆN FULL-BATCH")

    baseline = train_minibatch(
        data,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=len(data["train"][0]),
        patience=args.patience,
        seed=args.seed,
        early_stopping=False,
        progress=False,
        shuffle=False
    )

    # HUẤN LUYỆN MINI-BATCH + EARLY STOPPING
    print("\nHUẤN LUYỆN MINI-BATCH + EARLY STOPPING")

    improved = train_minibatch(
        data,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        seed=args.seed
    )

    experiments = [
        ("Full-batch", baseline),
        ("Mini-batch + Early Stopping", improved)
    ]

    # HUẤN LUYỆN MINI-BATCH KHÔNG EARLY STOPPING
    if args.check_full:

        print("\nHUẤN LUYỆN MINI-BATCH KHÔNG EARLY STOPPING")

        full = train_minibatch(
            data,
            learning_rate=args.learning_rate,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            seed=args.seed,
            early_stopping=False,
            progress=False
        )

        experiments.append(
            ("Mini-batch (đủ epoch)", full)
        )

    # SO SÁNH KẾT QUẢ
    print("\nSO SÁNH KẾT QUẢ")

    rows = []

    for name, result in experiments:

        test = result["test"]

        rows.append({
            "Thuật toán": name,
            "Epoch đã chạy": result["epochs"],
            "Epoch tốt nhất": result["best_epoch"],
            "Số lần cập nhật": result["updates"],
            "Loss Validation": f"{result['best_val_loss']:.6f}",
            "Validation Accuracy": f"{result['val']['accuracy']:.2%}",
            "Loss Test": f"{test['Loss Test']:.6f}",
            "Test Accuracy": f"{test['Độ chính xác']:.2%}",
            "Đúng": test["Số mẫu dự đoán đúng"],
            "Sai": test["Số mẫu dự đoán sai"]
        })

    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()