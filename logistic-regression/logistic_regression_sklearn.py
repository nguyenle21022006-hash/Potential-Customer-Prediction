import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss


def train_library(data, features, max_iter=1000):
    X_train, y_train = data["train"]

    # KHỞI TẠO MÔ HÌNH
    model = LogisticRegression(
        C=np.inf,
        solver="lbfgs",
        max_iter=max_iter,
        tol=1e-9
    )

    # HUẤN LUYỆN TRÊN TẬP TRAIN
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Setting penalty=None will ignore the C and l1_ratio parameters",
            category=UserWarning
        )
        model.fit(X_train, y_train)

    # LẤY w, b
    w = model.coef_[0].copy()
    b = float(model.intercept_[0])

    # KẾT QUẢ HUẤN LUYỆN
    result = {
        "mode": "sklearn",
        "features": features,
        "w": w,
        "b": b,
        "iterations": int(model.n_iter_[0]),
        "max_iter": max_iter,
    }

    # ĐÁNH GIÁ TẬP TRAIN
    y_hat_train = model.predict_proba(X_train)[:, 1]
    y_pred_train = model.predict(X_train)
    train_loss = log_loss(y_train, y_hat_train, labels=[0, 1])
    train_accuracy = accuracy_score(y_train, y_pred_train)

    result["train"] = {
        "loss": float(train_loss),
        "accuracy": float(train_accuracy),
        "correct": int(np.sum(y_pred_train == y_train)),
        "n": len(y_train),
        "actual": y_train,
        "probability": y_hat_train,
        "predicted": y_pred_train,
    }

    # ĐÁNH GIÁ TẬP VALIDATION
    X_val, y_val = data["val"]

    y_hat_val = model.predict_proba(X_val)[:, 1]
    y_pred_val = model.predict(X_val)
    val_loss = log_loss(y_val, y_hat_val, labels=[0, 1])
    val_accuracy = accuracy_score(y_val, y_pred_val)

    result["val"] = {
        "loss": float(val_loss),
        "accuracy": float(val_accuracy),
        "correct": int(np.sum(y_pred_val == y_val)),
        "n": len(y_val),
        "actual": y_val,
        "probability": y_hat_val,
        "predicted": y_pred_val,
    }

    # ĐÁNH GIÁ TẬP TEST
    X_test, y_test = data["test"]

    y_hat_test = model.predict_proba(X_test)[:, 1]
    y_pred_test = model.predict(X_test)
    test_loss = log_loss(y_test, y_hat_test, labels=[0, 1])
    test_accuracy = accuracy_score(y_test, y_pred_test)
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
