import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from knn_manual import (
    DATASETS,
    K_LIST,
    evaluate_test_once,
    fit_and_validate_manual,
    load_dataset,
)


# Train và Validation bằng sklearn
def fit_and_validate_sklearn(dataset_key: str, n_demo: int = 4):
    data = load_dataset(dataset_key)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]

    t0 = time.perf_counter()
    tuning_rows = []
    best_metric, best_k, best_val_acc = "euclidean", K_LIST[0], -1.0

    # Bước 1: fit tập Train, Bước 2: thử các giá trị K và khoảng cách trên Val
    for k in K_LIST:
        m_euc = KNeighborsClassifier(n_neighbors=k, metric="euclidean").fit(X_tr, y_tr)
        m_man = KNeighborsClassifier(n_neighbors=k, metric="manhattan").fit(X_tr, y_tr)
        acc_euc = accuracy_score(y_va, m_euc.predict(X_va))
        acc_man = accuracy_score(y_va, m_man.predict(X_va))
        tuning_rows.append({
            "K": k,
            "Euclidean Val Acc (%)": round(acc_euc * 100, 2),
            "Manhattan Val Acc (%)": round(acc_man * 100, 2),
        })
        for m, acc in [("euclidean", acc_euc), ("manhattan", acc_man)]:
            if acc > best_val_acc:
                best_val_acc, best_metric, best_k = acc, m, k

    model = KNeighborsClassifier(n_neighbors=best_k, metric=best_metric).fit(X_tr, y_tr)
    pred_va = model.predict(X_va)
    prob_va = model.predict_proba(X_va)[:, 1]
    demo_dist, demo_idx = model.kneighbors(X_va[:n_demo])
    val_ms = (time.perf_counter() - t0) * 1000

    # lấy hoạt ảnh trên 4 mẫu đầu của tập Validation
    demo_traces = []
    for i in range(min(n_demo, len(X_va))):
        nb_idx = demo_idx[i]
        nb_dist = demo_dist[i]
        nb_labels = y_tr[nb_idx]
        demo_traces.append({
            "val_idx": i,
            "neighbor_idx": nb_idx,
            "neighbor_dist": nb_dist,
            "neighbor_labels": nb_labels,
            "votes_0": int(np.sum(nb_labels == 0)),
            "votes_1": int(np.sum(nb_labels == 1)),
            "prob_1": float(prob_va[i]),
            "pred": int(pred_va[i]),
            "actual": int(y_va[i]),
        })

    return {
        "mode": "sklearn",
        "mode_name": "KNN thư viện (sklearn)",
        "dataset_key": dataset_key,
        "data": data,
        "best_metric": best_metric,
        "best_k": best_k,
        "tuning_df": pd.DataFrame(tuning_rows),
        "val_acc": best_val_acc * 100,
        "val_ms": val_ms,
        "demo_traces": demo_traces,
        "model": model,
    }


def compare_all_datasets():
    rows = []
    for key, (label, _) in DATASETS.items():
        v_man = fit_and_validate_manual(key, n_demo=1)
        t_man = evaluate_test_once(v_man)
        v_sk = fit_and_validate_sklearn(key, n_demo=1)
        t_sk = evaluate_test_once(v_sk)
        match = float(np.mean(t_man["pred_test"] == t_sk["pred_test"]) * 100)
        rows.append({
            "Bộ dữ liệu": label,
            "Số chiều": v_man["data"]["X_train"].shape[1],
            "Cấu hình tối ưu": f"{v_man['best_metric']}, K={v_man['best_k']}",
            "Val Acc (%)": round(v_man["val_acc"], 2),
            "Tự cài Test Acc (%)": round(t_man["test_acc"], 2),
            "Sklearn Test Acc (%)": round(t_sk["test_acc"], 2),
            "F1-Score (%)": round(t_man["f1"], 2),
            "Khớp (%)": round(match, 2),
        })
    return pd.DataFrame(rows)
