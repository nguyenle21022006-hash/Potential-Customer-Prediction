from __future__ import annotations

import time
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from rf_manual import (
    DATASETS,
    DEFAULT_MAX_DEPTH,
    DEFAULT_MIN_SAMPLES_LEAF,
    DEFAULT_MIN_SAMPLES_SPLIT,
    DEFAULT_SEED,
    K_LIST,
    collect_used_features,
    evaluate_test_once,
    fit_and_validate_manual,
    load_dataset,
    normalize_m,
)


# Chuyển cây sklearn sang cùng cấu trúc dict để vẽ
def sklearn_tree_to_node(estimator, feature_names: List[str]) -> Tuple[dict, int, int, int]:
    t = estimator.tree_
    n_leaves = 0
    max_d = 0

    def build(node_id: int, depth: int) -> dict:
        nonlocal n_leaves, max_d
        max_d = max(max_d, depth)
        n_samples = int(t.n_node_samples[node_id])
        val = t.value[node_id][0]
        total_v = float(np.sum(val))
        if abs(total_v - n_samples) > 1e-3 and total_v > 0:
            counts = [int(round(val[0] / total_v * n_samples)), int(round(val[1] / total_v * n_samples))]
        else:
            counts = [int(round(val[0])), int(round(val[1]))]

        pred = 0 if counts[0] >= counts[1] else 1
        prob_1 = float(counts[1] / n_samples) if n_samples > 0 else 0.0
        gini = float(t.impurity[node_id])

        left_id = int(t.children_left[node_id])
        right_id = int(t.children_right[node_id])
        if left_id == -1 and right_id == -1:
            n_leaves += 1
            return {
                "node_id": int(node_id),
                "is_leaf": True,
                "depth": depth,
                "n_samples": n_samples,
                "counts": counts,
                "gini": gini,
                "prediction": pred,
                "prob_1": prob_1,
            }

        f_idx = int(t.feature[node_id])
        thr = float(t.threshold[node_id])
        n_l = int(t.n_node_samples[left_id])
        n_r = int(t.n_node_samples[right_id])
        g_l = float(t.impurity[left_id])
        g_r = float(t.impurity[right_id])
        wg = (n_l / n_samples) * g_l + (n_r / n_samples) * g_r
        gain = max(0.0, gini - wg)

        return {
            "node_id": int(node_id),
            "is_leaf": False,
            "depth": depth,
            "n_samples": n_samples,
            "counts": counts,
            "gini": gini,
            "gini_gain": float(gain),
            "gini_left": g_l,
            "gini_right": g_r,
            "n_left": n_l,
            "n_right": n_r,
            "feature_idx": f_idx,
            "feature_name": feature_names[f_idx],
            "threshold": thr,
            "prediction": pred,
            "prob_1": prob_1,
            "left": build(left_id, depth + 1),
            "right": build(right_id, depth + 1),
        }

    root = build(0, 0)
    return root, int(t.node_count), n_leaves, max_d


def _trace_sklearn_tree(root: dict, x: np.ndarray) -> Tuple[int, float, List[int], List[str]]:
    node = root
    path_ids: List[int] = []
    rules: List[str] = []
    while node is not None:
        path_ids.append(node["node_id"])
        if node["is_leaf"]:
            return int(node["prediction"]), float(node["prob_1"]), path_ids, rules
        f_idx = node["feature_idx"]
        val = float(x[f_idx])
        thr = float(node["threshold"])
        fname = node["feature_name"]
        if val <= thr:
            rules.append(f"{fname} = {val:.2f} <= {thr:.2f} (Trái)")
            node = node["left"]
        else:
            rules.append(f"{fname} = {val:.2f} > {thr:.2f} (Phải)")
            node = node["right"]
    return 0, 0.0, path_ids, rules


# Train và Validation bằng sklearn
def fit_and_validate_sklearn(
    dataset_key: str,
    max_features: Optional[int] = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
    n_demo: int = 3,
    random_state: int = DEFAULT_SEED,
) -> dict:
    data = load_dataset(dataset_key)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    feat_names = data["feature_cols"]
    m_features = normalize_m(data["n_features"], max_features)
    max_k = max(K_LIST)

    t0 = time.perf_counter()
    sk_models = {}
    for k in K_LIST:
        clf = RandomForestClassifier(
            n_estimators=k,
            criterion="gini",
            max_features=m_features,
            max_depth=max_depth,
            min_samples_split=DEFAULT_MIN_SAMPLES_SPLIT,
            min_samples_leaf=DEFAULT_MIN_SAMPLES_LEAF,
            bootstrap=True,
            random_state=random_state,
        )
        clf.fit(X_tr, y_tr)
        sk_models[k] = clf
    train_ms = (time.perf_counter() - t0) * 1000

    t_val = time.perf_counter()
    tuning_rows = []
    best_k = K_LIST[0]
    best_val_acc = -1.0

    for k in K_LIST:
        clf = sk_models[k]
        p_va = clf.predict(X_va)
        p_tr = clf.predict(X_tr)
        acc_va = accuracy_score(y_va, p_va)
        acc_tr = accuracy_score(y_tr, p_tr)
        f1_va = f1_score(y_va, p_va, zero_division=0)
        tuning_rows.append({
            "K": k,
            "Train Acc (%)": round(acc_tr * 100, 2),
            "Val Acc (%)": round(acc_va * 100, 2),
            "Val F1 (%)": round(f1_va * 100, 2),
        })
        if acc_va > best_val_acc:
            best_val_acc = acc_va
            best_k = k
    val_ms = (time.perf_counter() - t_val) * 1000

    model = sk_models[best_k]
    full_clf = sk_models[max_k]
    trees_info = []
    for idx, est in enumerate(full_clf.estimators_):
        root, n_nodes, n_leaves, act_depth = sklearn_tree_to_node(est, feat_names)
        used_f: set = set()
        collect_used_features(root, used_f)
        sorted_f = sorted(used_f)
        trees_info.append({
            "tree_idx": idx,
            "root": root,
            "bootstrap": None,
            "boot_counts": None,
            "feature_indices": np.array(sorted_f, dtype=int),
            "feature_names": [feat_names[j] for j in sorted_f],
            "n_nodes": n_nodes,
            "n_leaves": n_leaves,
            "actual_depth": act_depth,
        })

    demo_traces = []
    pred_va_best = model.predict(X_va[:n_demo])
    prob_va_best = model.predict_proba(X_va[:n_demo])[:, 1]
    best_tree_roots = [sklearn_tree_to_node(est, feat_names)[0] for est in model.estimators_]
    for i in range(min(n_demo, len(X_va))):
        x = X_va[i]
        t_traces = []
        votes_0, votes_1 = 0, 0
        for t_i, root in enumerate(best_tree_roots):
            p_t, pr_t, pids, rules = _trace_sklearn_tree(root, x)
            if p_t == 1:
                votes_1 += 1
            else:
                votes_0 += 1
            used_f = set()
            collect_used_features(root, used_f)
            t_traces.append({
                "tree_idx": t_i,
                "pred": p_t,
                "prob_leaf": pr_t,
                "path_ids": pids,
                "rules": rules,
                "feature_names": [feat_names[j] for j in sorted(used_f)],
            })
        demo_traces.append({
            "val_idx": i,
            "actual": int(y_va[i]),
            "votes_0": votes_0,
            "votes_1": votes_1,
            "prob_1": float(prob_va_best[i]),
            "pred": int(pred_va_best[i]),
            "tree_traces": t_traces,
            "best_tree_roots": best_tree_roots,
            "features": {feat_names[j]: float(x[j]) for j in range(len(feat_names))},
        })

    return {
        "mode": "sklearn",
        "mode_name": "Random Forest Thư Viện (Scikit-learn)",
        "dataset_key": dataset_key,
        "data": data,
        "m_features": m_features,
        "max_depth": max_depth,
        "random_state": random_state,
        "best_k": best_k,
        "tuning_df": pd.DataFrame(tuning_rows),
        "val_acc": best_val_acc * 100,
        "train_ms": train_ms,
        "val_ms": val_ms,
        "trees_info": trees_info,
        "demo_traces": demo_traces,
        "model": model,
        "sk_models": sk_models,
    }


def compare_manual_vs_sklearn(
    dataset_key: str,
    max_features: Optional[int] = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
    random_state: int = DEFAULT_SEED,
) -> dict:
    v_man = fit_and_validate_manual(dataset_key, max_features, max_depth, n_demo=1, random_state=random_state)
    t_man = evaluate_test_once(v_man)
    v_sk = fit_and_validate_sklearn(dataset_key, max_features, max_depth, n_demo=1, random_state=random_state)
    t_sk = evaluate_test_once(v_sk)

    match_rate = float(np.mean(t_man["pred_test"] == t_sk["pred_test"]) * 100)
    summary_df = pd.DataFrame([
        {
            "Mô hình": "Tự cài (NumPy)",
            "Best K": v_man["best_k"],
            "m / n": f"{v_man['m_features']}/{v_man['data']['n_features']}",
            "Depth": max_depth,
            "Val Acc (%)": round(v_man["val_acc"], 2),
            "Test Acc (%)": round(t_man["test_acc"], 2),
            "Precision (%)": round(t_man["precision"], 2),
            "Recall (%)": round(t_man["recall"], 2),
            "F1 (%)": round(t_man["f1"], 2),
            "Train (ms)": round(v_man["train_ms"], 1),
            "Test (ms)": round(t_man["test_ms"], 1),
        },
        {
            "Mô hình": "Thư viện (sklearn)",
            "Best K": v_sk["best_k"],
            "m / n": f"{v_sk['m_features']}/{v_sk['data']['n_features']}",
            "Depth": max_depth,
            "Val Acc (%)": round(v_sk["val_acc"], 2),
            "Test Acc (%)": round(t_sk["test_acc"], 2),
            "Precision (%)": round(t_sk["precision"], 2),
            "Recall (%)": round(t_sk["recall"], 2),
            "F1 (%)": round(t_sk["f1"], 2),
            "Train (ms)": round(v_sk["train_ms"], 1),
            "Test (ms)": round(t_sk["test_ms"], 1),
        },
    ])

    k_compare_df = pd.DataFrame({
        "K": K_LIST,
        "Manual Val (%)": v_man["tuning_df"]["Val Acc (%)"].to_numpy(),
        "Sklearn Val (%)": v_sk["tuning_df"]["Val Acc (%)"].to_numpy(),
    })

    return {
        "v_man": v_man,
        "t_man": t_man,
        "v_sk": v_sk,
        "t_sk": t_sk,
        "match_rate": match_rate,
        "summary_df": summary_df,
        "k_compare_df": k_compare_df,
    }


def compare_all_datasets(
    max_depth: int = DEFAULT_MAX_DEPTH,
    random_state: int = DEFAULT_SEED,
) -> pd.DataFrame:
    rows = []
    for key, (label, _) in DATASETS.items():
        cmp_res = compare_manual_vs_sklearn(key, max_features=None, max_depth=max_depth, random_state=random_state)
        v_man, t_man = cmp_res["v_man"], cmp_res["t_man"]
        v_sk, t_sk = cmp_res["v_sk"], cmp_res["t_sk"]
        rows.append({
            "Bộ dữ liệu": label,
            "m / n": f"{v_man['m_features']}/{v_man['data']['n_features']}",
            "Best K (TC/SK)": f"{v_man['best_k']} / {v_sk['best_k']}",
            "Val Acc TC (%)": round(v_man["val_acc"], 2),
            "Test Acc TC (%)": round(t_man["test_acc"], 2),
            "Test Acc SK (%)": round(t_sk["test_acc"], 2),
            "F1 TC (%)": round(t_man["f1"], 2),
            "Khớp (%)": round(cmp_res["match_rate"], 2),
        })
    return pd.DataFrame(rows)
