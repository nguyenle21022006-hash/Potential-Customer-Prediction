import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

TARGET = "PurchaseStatus"
CLASS_NAMES = ["Không mua (0)", "Có mua (1)"]

DATASETS = {
    "fe_scaled": ("Feature Engineering (StandardScaler)", "fe_scaled"),
    "scaled": ("Gốc (StandardScaler)", "scaled"),
    "pca": ("PCA (10 chiều)", "pca"),
}

_DATA_CACHE = {}
_TEST_CACHE = {}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def bce_loss(y_true, y_prob):
    p = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def load_data(data_dir, suffix):
    cache_key = (str(data_dir), suffix)
    if cache_key in _DATA_CACHE:
        return _DATA_CACHE[cache_key]

    train = pd.read_csv(data_dir / f"train_{suffix}.csv")
    val = pd.read_csv(data_dir / f"val_{suffix}.csv")
    test = pd.read_csv(data_dir / f"test_{suffix}.csv")

    features = train.columns.drop(TARGET).tolist()
    X_train = train[features].to_numpy(dtype=float)
    y_train = train[TARGET].to_numpy(dtype=int)
    X_val = val[features].to_numpy(dtype=float)
    y_val = val[TARGET].to_numpy(dtype=int)
    X_test = test[features].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=int)

    data = {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }
    _DATA_CACHE[cache_key] = (data, features)
    return data, features


# Train và Validation
def fit_and_validate_manual(data, features, dataset_key, learning_rate=0.1, epochs=1000, n_demo=3):
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]

    m, n = X_train.shape
    t0 = time.perf_counter()

    # Bước 1: khởi tạo w, b
    w = np.zeros(n)
    b = 0.0

    best_val_loss = float("inf")
    best_epoch = 1
    best_w = w.copy()
    best_b = b
    best_z_val = None
    best_y_hat_val = None
    history = []
    epoch1_trace = None

    for epoch in range(1, epochs + 1):
        old_w, old_b = w.copy(), b

        # Bước 2: tính z và xác suất sigmoid
        z = X_train @ w + b
        y_hat = sigmoid(z)

        # Bước 3: tính loss
        loss = bce_loss(y_train, y_hat)

        # Bước 4: tính đạo hàm dw, db
        error = y_hat - y_train
        dw = (X_train.T @ error) / m
        db = float(np.mean(error))

        # Bước 5: cập nhật w, b
        w = w - learning_rate * dw
        b = b - learning_rate * db

        # Giai đoạn 2: kiểm tra loss trên Validation
        z_val = X_val @ w + b
        y_hat_val = sigmoid(z_val)
        val_loss = bce_loss(y_val, y_hat_val)

        if epoch == 1:
            epoch1_trace = {
                "old_w": old_w, "old_b": float(old_b),
                "z0": float(z[0]), "p0": float(y_hat[0]),
                "loss": loss, "dw": dw.copy(), "db": db,
                "new_w": w.copy(), "new_b": float(b),
                "val_loss": val_loss,
            }

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_w = w.copy()
            best_b = float(b)
            best_z_val = z_val.copy()
            best_y_hat_val = y_hat_val.copy()

        history.append((epoch, loss, val_loss))

    train_ms = (time.perf_counter() - t0) * 1000
    y_pred_val = (best_y_hat_val >= 0.5).astype(int)
    val_acc = accuracy_score(y_val, y_pred_val) * 100

    demo_traces = []
    for i in range(min(n_demo, len(X_val))):
        contribs = X_val[i] * best_w
        demo_traces.append({
            "val_idx": i,
            "x": X_val[i].copy(),
            "contribs": contribs,
            "z": float(best_z_val[i]),
            "prob_1": float(best_y_hat_val[i]),
            "pred": int(y_pred_val[i]),
            "actual": int(y_val[i]),
        })

    return {
        "mode": "manual",
        "mode_name": "Logistic tự cài (NumPy)",
        "dataset_key": dataset_key,
        "dataset_label": DATASETS[dataset_key][0],
        "data": data,
        "features": features,
        "w": best_w,
        "b": best_b,
        "learning_rate": learning_rate,
        "epochs": epochs,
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


def _test_cache_key(val_bundle):
    return (
        val_bundle["mode"],
        val_bundle["dataset_key"],
        round(float(val_bundle["learning_rate"]), 6),
        int(val_bundle["epochs"]),
        int(val_bundle.get("batch_size", 0)),
        int(val_bundle.get("patience", 0)),
    )


# Giai đoạn 3: test
def evaluate_test_once(val_bundle):
    ck = _test_cache_key(val_bundle)
    if ck in _TEST_CACHE:
        return _TEST_CACHE[ck]

    X_test, y_test = val_bundle["data"]["test"]
    t0 = time.perf_counter()

    if val_bundle["mode"] in ("manual", "minibatch"):
        z_test = X_test @ val_bundle["w"] + val_bundle["b"]
        prob_test = sigmoid(z_test)
        pred_test = (prob_test >= 0.5).astype(int)
    else:
        clf = val_bundle["model"]
        prob_test = clf.predict_proba(X_test)[:, 1]
        pred_test = clf.predict(X_test)
        z_test = X_test @ val_bundle["w"] + val_bundle["b"]

    test_ms = (time.perf_counter() - t0) * 1000
    res = {
        "z_test": z_test,
        "prob_test": prob_test,
        "pred_test": pred_test,
        "test_loss": bce_loss(y_test, prob_test),
        "test_acc": accuracy_score(y_test, pred_test) * 100,
        "precision": precision_score(y_test, pred_test, zero_division=0) * 100,
        "recall": recall_score(y_test, pred_test, zero_division=0) * 100,
        "f1": f1_score(y_test, pred_test, zero_division=0) * 100,
        "cm": confusion_matrix(y_test, pred_test, labels=[0, 1]),
        "report": classification_report(y_test, pred_test, target_names=CLASS_NAMES, digits=4, zero_division=0),
        "test_ms": test_ms,
        "run_count": 1,
    }
    _TEST_CACHE[ck] = res
    return res


def get_match_rate(dataset_key, learning_rate, epochs, mode="manual", batch_size=0, patience=0):
    k_a = (mode, dataset_key, round(float(learning_rate), 6), int(epochs), int(batch_size), int(patience))
    k_sk = ("sklearn", dataset_key, round(float(learning_rate), 6), int(epochs), 0, 0)
    if k_a in _TEST_CACHE and k_sk in _TEST_CACHE:
        return float(np.mean(_TEST_CACHE[k_a]["pred_test"] == _TEST_CACHE[k_sk]["pred_test"]) * 100)
    return None


def train_manual(data, features, learning_rate=0.1, epochs=1000, use_best=True, progress=None):
    vb = fit_and_validate_manual(data, features, "fe_scaled", learning_rate=learning_rate, epochs=epochs)
    te = evaluate_test_once(vb)
    return {"val_bundle": vb, "test_result": te}
