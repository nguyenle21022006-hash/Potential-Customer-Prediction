import time
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from logistic_regression_manual import DATASETS, bce_loss, evaluate_test_once


# Train và Validation bằng sklearn
def fit_and_validate_sklearn(data, features, dataset_key, learning_rate=0.1, epochs=1000, n_demo=3):
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=epochs, tol=1e-9)
        model.fit(X_train, y_train)
    train_ms = (time.perf_counter() - t0) * 1000

    w = model.coef_[0].copy()
    b = float(model.intercept_[0])
    n_iter = int(model.n_iter_[0])

    prob_tr = model.predict_proba(X_train)[:, 1]
    train_loss = bce_loss(y_train, prob_tr)

    z_val = X_val @ w + b
    prob_val = model.predict_proba(X_val)[:, 1]
    pred_val = model.predict(X_val)
    val_loss = bce_loss(y_val, prob_val)
    val_acc = accuracy_score(y_val, pred_val) * 100

    demo_traces = []
    for i in range(min(n_demo, len(X_val))):
        demo_traces.append({
            "val_idx": i,
            "x": X_val[i].copy(),
            "contribs": X_val[i] * w,
            "z": float(z_val[i]),
            "prob_1": float(prob_val[i]),
            "pred": int(pred_val[i]),
            "actual": int(y_val[i]),
        })

    return {
        "mode": "sklearn",
        "mode_name": "Logistic thư viện (sklearn)",
        "dataset_key": dataset_key,
        "dataset_label": DATASETS[dataset_key][0],
        "data": data,
        "features": features,
        "w": w,
        "b": b,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "best_epoch": n_iter,
        "iterations": n_iter,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_acc": float(val_acc),
        "val_z": z_val,
        "val_prob": prob_val,
        "val_pred": pred_val,
        "history": None,
        "epoch1_trace": None,
        "demo_traces": demo_traces,
        "train_ms": train_ms,
        "model": model,
    }


def train_library(data, features, max_iter=1000):
    vb = fit_and_validate_sklearn(data, features, "fe_scaled", epochs=max_iter)
    te = evaluate_test_once(vb)
    return {"val_bundle": vb, "test_result": te}
