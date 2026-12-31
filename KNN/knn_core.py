from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"

TARGET = "PurchaseStatus"
CLASS_NAMES = ["Không mua (0)", "Có mua (1)"]
K_LIST = [1, 2, 3, 4, 5, 6, 7, 9, 11, 15]

DATASETS = {
    "fe_scaled": ("Feature Engineering (StandardScaler)", "fe_scaled"),
    "scaled": ("Gốc (StandardScaler)", "scaled"),
    "pca": ("PCA (10 chiều)", "pca"),
}

_DATA_CACHE = {}
_TEST_CACHE = {}


def load_dataset(dataset_key: str):
    if dataset_key in _DATA_CACHE:
        return _DATA_CACHE[dataset_key]

    label, prefix = DATASETS[dataset_key]
    tr = pd.read_csv(DATA_DIR / f"train_{prefix}.csv")
    va = pd.read_csv(DATA_DIR / f"val_{prefix}.csv")
    te = pd.read_csv(DATA_DIR / f"test_{prefix}.csv")

    feature_cols = [c for c in tr.columns if c != TARGET]
    X_train, y_train = tr[feature_cols].to_numpy(dtype=float), tr[TARGET].to_numpy(dtype=int)
    X_val, y_val = va[feature_cols].to_numpy(dtype=float), va[TARGET].to_numpy(dtype=int)
    X_test, y_test = te[feature_cols].to_numpy(dtype=float), te[TARGET].to_numpy(dtype=int)

    # chiếu 2D từ Train để minh họa hoạt ảnh trên Train & Validation
    pca2 = PCA(n_components=2, random_state=42)
    X_train_2d = pca2.fit_transform(X_train)
    X_val_2d = pca2.transform(X_val)

    data = {
        "key": dataset_key,
        "label": label,
        "feature_cols": feature_cols,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "X_train_2d": X_train_2d,
        "X_val_2d": X_val_2d,
    }
    _DATA_CACHE[dataset_key] = data
    return data


def get_topk_neighbors(X_query, X_ref, metric="euclidean", max_k=15, batch_size=256):
    n_q = X_query.shape[0]
    topk_idx = np.zeros((n_q, max_k), dtype=int)
    topk_dist = np.zeros((n_q, max_k), dtype=float)

    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        batch = X_query[start:end]
        if metric == "euclidean":
            dists = np.sqrt(np.sum((batch[:, None, :] - X_ref[None, :, :]) ** 2, axis=2))
        elif metric == "manhattan":
            dists = np.sum(np.abs(batch[:, None, :] - X_ref[None, :, :]), axis=2)
        else:
            raise ValueError("Chỉ hỗ trợ euclidean hoặc manhattan")

        idx = np.argsort(dists, axis=1)[:, :max_k]
        topk_idx[start:end] = idx
        topk_dist[start:end] = np.take_along_axis(dists, idx, axis=1)

    return topk_idx, topk_dist


def predict_from_topk(topk_idx, y_ref, k):
    k_labels = y_ref[topk_idx[:, :k]]
    preds = np.zeros(k_labels.shape[0], dtype=int)
    probs = np.zeros(k_labels.shape[0], dtype=float)
    for i in range(k_labels.shape[0]):
        counts = np.bincount(k_labels[i], minlength=2)
        preds[i] = int(np.argmax(counts))
        probs[i] = counts[1] / k
    return preds, probs


# Giai đoạn 1 & 2: chỉ dùng Train và Validation (không đụng tập Test)
def fit_and_validate(mode: str, dataset_key: str, n_demo: int = 4):
    data = load_dataset(dataset_key)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    max_k = max(K_LIST)

    t0 = time.perf_counter()
    tuning_rows = []
    best_metric, best_k, best_val_acc = "euclidean", K_LIST[0], -1.0

    if mode == "manual":
        tk_euc, d_euc = get_topk_neighbors(X_va, X_tr, metric="euclidean", max_k=max_k)
        tk_man, d_man = get_topk_neighbors(X_va, X_tr, metric="manhattan", max_k=max_k)

        for k in K_LIST:
            p_euc, _ = predict_from_topk(tk_euc, y_tr, k)
            p_man, _ = predict_from_topk(tk_man, y_tr, k)
            acc_euc = accuracy_score(y_va, p_euc)
            acc_man = accuracy_score(y_va, p_man)
            tuning_rows.append({
                "K": k,
                "Euclidean Val Acc (%)": round(acc_euc * 100, 2),
                "Manhattan Val Acc (%)": round(acc_man * 100, 2),
            })
            for m, acc in [("euclidean", acc_euc), ("manhattan", acc_man)]:
                if acc > best_val_acc:
                    best_val_acc, best_metric, best_k = acc, m, k

        best_tk = tk_euc if best_metric == "euclidean" else tk_man
        best_dist = d_euc if best_metric == "euclidean" else d_man
        pred_va, prob_va = predict_from_topk(best_tk, y_tr, best_k)
        demo_idx = best_tk[:n_demo, :best_k]
        demo_dist = best_dist[:n_demo, :best_k]
        model = None
        mode_name = "KNN Tự Cài (From Scratch)"
    else:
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
        mode_name = "KNN Thư Viện (Scikit-learn)"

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
        "mode": mode,
        "mode_name": mode_name,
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


# Giai đoạn 3: Chạy Test đúng 1 lần duy nhất cho mỗi (mode, dataset) rồi lưu cache
def evaluate_test_once(val_bundle: dict):
    cache_key = (val_bundle["mode"], val_bundle["dataset_key"])
    if cache_key in _TEST_CACHE:
        return _TEST_CACHE[cache_key]

    data = val_bundle["data"]
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_te, y_te = data["X_test"], data["y_test"]
    best_metric, best_k = val_bundle["best_metric"], val_bundle["best_k"]

    t0 = time.perf_counter()
    if val_bundle["mode"] == "manual":
        topk_te_idx, _ = get_topk_neighbors(X_te, X_tr, metric=best_metric, max_k=best_k)
        pred_te, prob_te = predict_from_topk(topk_te_idx, y_tr, best_k)
    else:
        model = val_bundle["model"]
        pred_te = model.predict(X_te)
        prob_te = model.predict_proba(X_te)[:, 1]
    test_ms = (time.perf_counter() - t0) * 1000

    res = {
        "pred_test": pred_te,
        "prob_test": prob_te,
        "test_acc": accuracy_score(y_te, pred_te) * 100,
        "precision": precision_score(y_te, pred_te, zero_division=0) * 100,
        "recall": recall_score(y_te, pred_te, zero_division=0) * 100,
        "f1": f1_score(y_te, pred_te, zero_division=0) * 100,
        "cm": confusion_matrix(y_te, pred_te),
        "report": classification_report(y_te, pred_te, target_names=CLASS_NAMES, digits=4, zero_division=0),
        "test_ms": test_ms,
        "run_count": 1,
    }
    _TEST_CACHE[cache_key] = res
    return res


def get_match_rate(dataset_key: str):
    man_key = ("manual", dataset_key)
    sk_key = ("sklearn", dataset_key)
    if man_key in _TEST_CACHE and sk_key in _TEST_CACHE:
        return float(np.mean(_TEST_CACHE[man_key]["pred_test"] == _TEST_CACHE[sk_key]["pred_test"]) * 100)
    return None


def compare_all_datasets():
    rows = []
    for key, (label, _) in DATASETS.items():
        v_man = fit_and_validate("manual", key, n_demo=1)
        t_man = evaluate_test_once(v_man)
        v_sk = fit_and_validate("sklearn", key, n_demo=1)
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
