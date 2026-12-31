from __future__ import annotations

from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"

TARGET = "PurchaseStatus"
CLASS_NAMES = ["Không mua (0)", "Có mua (1)"]

# Chỉ chọn các giá trị K lẻ từ 3 đến 9 để tránh hòa phiếu
K_LIST = [3, 5, 7, 9]

DEFAULT_MAX_DEPTH = 4
DEFAULT_MIN_SAMPLES_SPLIT = 5
DEFAULT_MIN_SAMPLES_LEAF = 2
DEFAULT_SEED = 42

# Các bộ dữ liệu chưa scale phù hợp nhất với Random Forest (ngưỡng rẽ nhánh dễ đọc)
DATASETS = {
    "fe": ("Feature Engineering (chưa scale)", "fe"),
    "encoded": ("Gốc One-Hot (chưa scale)", "encoded"),
    "clean": ("Gốc đã làm sạch (chưa scale)", "clean"),
}

_DATA_CACHE: Dict[str, dict] = {}
_TEST_CACHE: Dict[tuple, dict] = {}


def load_dataset(dataset_key: str) -> dict:
    if dataset_key in _DATA_CACHE:
        return _DATA_CACHE[dataset_key]

    label, prefix = DATASETS[dataset_key]
    tr = pd.read_csv(DATA_DIR / f"train_{prefix}.csv")
    va = pd.read_csv(DATA_DIR / f"val_{prefix}.csv")
    te = pd.read_csv(DATA_DIR / f"test_{prefix}.csv")

    feature_cols = [c for c in tr.columns if c != TARGET]
    X_train = tr[feature_cols].to_numpy(dtype=float)
    y_train = tr[TARGET].to_numpy(dtype=int)
    X_val = va[feature_cols].to_numpy(dtype=float)
    y_val = va[TARGET].to_numpy(dtype=int)
    X_test = te[feature_cols].to_numpy(dtype=float)
    y_test = te[TARGET].to_numpy(dtype=int)

    n_features = len(feature_cols)
    default_m = max(1, min(n_features - 1, int(np.sqrt(n_features))))

    data = {
        "key": dataset_key,
        "label": label,
        "feature_cols": feature_cols,
        "n_features": n_features,
        "default_m": default_m,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }
    _DATA_CACHE[dataset_key] = data
    return data


def _normalize_m(n_features: int, max_features: Optional[int]) -> int:
    if max_features is None:
        m = int(np.sqrt(n_features))
    else:
        m = int(max_features)
    return max(1, min(n_features - 1, m))


# ==================== CÁC HÀM TOÁN HỌC THUẦN NUMPY ====================

def gini_impurity(y: np.ndarray) -> float:
    """Gini(S) = 1 - sum(p_c^2)."""
    n = y.shape[0]
    if n == 0:
        return 0.0
    counts = np.bincount(y, minlength=2)
    probs = counts / n
    return float(1.0 - np.sum(probs ** 2))


def create_bootstrap(n_samples: int, rng: np.random.Generator) -> dict:
    """Lấy mẫu có hoàn lại (bootstrap) kích thước N từ tập train."""
    boot_idx = rng.integers(0, n_samples, size=n_samples)
    in_bag = np.zeros(n_samples, dtype=bool)
    in_bag[boot_idx] = True
    unique_idx = np.flatnonzero(in_bag)
    oob_idx = np.flatnonzero(~in_bag)
    return {
        "boot_idx": boot_idx,
        "unique_idx": unique_idx,
        "oob_idx": oob_idx,
        "n_total": int(n_samples),
        "n_unique": int(unique_idx.size),
        "n_duplicates": int(n_samples - unique_idx.size),
        "n_oob": int(oob_idx.size),
    }


def find_best_split_gini(
    X: np.ndarray,
    y: np.ndarray,
    feature_indices: np.ndarray,
    feature_names: List[str],
    min_samples_leaf: int = DEFAULT_MIN_SAMPLES_LEAF,
    max_thresholds: int = 64,
) -> Tuple[Optional[int], Optional[float], float, float, float, float, int, int, List[dict]]:
    """
    Tìm cặp (feature, threshold) tối đa hóa GiniGain:
        GiniGain = Gini(parent) - [ (nL/n)*Gini(left) + (nR/n)*Gini(right) ]
    Trả về thêm bảng ứng viên tốt nhất theo từng thuộc tính để hiển thị trực quan.
    """
    n_samples = y.shape[0]
    parent_gini = gini_impurity(y)

    best_feat: Optional[int] = None
    best_thresh: Optional[float] = None
    best_gain = -1.0
    best_g_left = 0.0
    best_g_right = 0.0
    best_n_left = 0
    best_n_right = 0
    candidates: List[dict] = []

    if n_samples < 2 * min_samples_leaf or parent_gini == 0.0:
        return best_feat, best_thresh, 0.0, parent_gini, 0.0, 0.0, 0, 0, candidates

    for f_idx in feature_indices:
        col = X[:, f_idx]
        unique_vals = np.unique(col)
        if unique_vals.size <= 1:
            candidates.append({
                "feature_idx": int(f_idx),
                "feature_name": feature_names[f_idx],
                "threshold": None,
                "gini_left": 0.0,
                "gini_right": 0.0,
                "weighted_gini": parent_gini,
                "gini_gain": 0.0,
                "n_left": 0,
                "n_right": 0,
            })
            continue

        if unique_vals.size - 1 <= max_thresholds:
            thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0
        else:
            qs = np.linspace(0.0, 1.0, max_thresholds + 2)[1:-1]
            thresholds = np.unique(np.quantile(col, qs))

        f_best_gain = -1.0
        f_best_info = None

        for t in thresholds:
            left_mask = col <= t
            n_left = int(np.sum(left_mask))
            n_right = n_samples - n_left
            if n_left < min_samples_leaf or n_right < min_samples_leaf:
                continue

            y_left = y[left_mask]
            y_right = y[~left_mask]
            g_left = gini_impurity(y_left)
            g_right = gini_impurity(y_right)
            weighted_g = (n_left / n_samples) * g_left + (n_right / n_samples) * g_right
            gain = parent_gini - weighted_g

            if gain > f_best_gain:
                f_best_gain = gain
                f_best_info = (float(t), g_left, g_right, weighted_g, n_left, n_right)

        if f_best_info is not None:
            t, g_l, g_r, wg, n_l, n_r = f_best_info
            candidates.append({
                "feature_idx": int(f_idx),
                "feature_name": feature_names[f_idx],
                "threshold": t,
                "gini_left": float(g_l),
                "gini_right": float(g_r),
                "weighted_gini": float(wg),
                "gini_gain": float(f_best_gain),
                "n_left": int(n_l),
                "n_right": int(n_r),
            })
            if f_best_gain > best_gain:
                best_gain = float(f_best_gain)
                best_feat = int(f_idx)
                best_thresh = t
                best_g_left = float(g_l)
                best_g_right = float(g_r)
                best_n_left = int(n_l)
                best_n_right = int(n_r)
        else:
            candidates.append({
                "feature_idx": int(f_idx),
                "feature_name": feature_names[f_idx],
                "threshold": None,
                "gini_left": 0.0,
                "gini_right": 0.0,
                "weighted_gini": parent_gini,
                "gini_gain": 0.0,
                "n_left": 0,
                "n_right": 0,
            })

    candidates.sort(key=lambda item: item["gini_gain"], reverse=True)
    if best_gain <= 0.0:
        return None, None, 0.0, parent_gini, 0.0, 0.0, 0, 0, candidates

    return (
        best_feat,
        best_thresh,
        best_gain,
        parent_gini,
        best_g_left,
        best_g_right,
        best_n_left,
        best_n_right,
        candidates,
    )


class DecisionTreeGini:
    """Cây quyết định phân loại nhị phân xây thủ công bằng NumPy & GiniGain."""

    def __init__(
        self,
        max_depth: int = DEFAULT_MAX_DEPTH,
        min_samples_split: int = DEFAULT_MIN_SAMPLES_SPLIT,
        min_samples_leaf: int = DEFAULT_MIN_SAMPLES_LEAF,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root: Optional[dict] = None
        self._next_id = 0
        self.n_nodes = 0
        self.n_leaves = 0
        self.actual_depth = 0

    def _new_id(self) -> int:
        nid = self._next_id
        self._next_id += 1
        return nid

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_indices: np.ndarray,
        feature_names: List[str],
    ) -> "DecisionTreeGini":
        self._next_id = 0
        self.n_nodes = 0
        self.n_leaves = 0
        self.actual_depth = 0
        self.root = self._build(X, y, feature_indices, feature_names, depth=0)
        return self

    def _build(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_indices: np.ndarray,
        feature_names: List[str],
        depth: int,
    ) -> dict:
        self.n_nodes += 1
        self.actual_depth = max(self.actual_depth, depth)

        counts = np.bincount(y, minlength=2)
        n_samples = int(y.shape[0])
        pred = int(np.argmax(counts))
        prob_1 = float(counts[1] / n_samples) if n_samples > 0 else 0.0
        node_gini = gini_impurity(y)
        node_id = self._new_id()

        stop = (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or node_gini == 0.0
        )

        if stop:
            self.n_leaves += 1
            return {
                "node_id": node_id,
                "is_leaf": True,
                "depth": depth,
                "n_samples": n_samples,
                "counts": [int(counts[0]), int(counts[1])],
                "gini": float(node_gini),
                "prediction": pred,
                "prob_1": prob_1,
            }

        (
            best_feat,
            best_thresh,
            best_gain,
            parent_gini,
            g_left,
            g_right,
            n_left,
            n_right,
            candidates,
        ) = find_best_split_gini(
            X, y, feature_indices, feature_names, min_samples_leaf=self.min_samples_leaf
        )

        if best_feat is None or best_thresh is None or best_gain <= 1e-12:
            self.n_leaves += 1
            return {
                "node_id": node_id,
                "is_leaf": True,
                "depth": depth,
                "n_samples": n_samples,
                "counts": [int(counts[0]), int(counts[1])],
                "gini": float(parent_gini),
                "prediction": pred,
                "prob_1": prob_1,
                "split_candidates": candidates,
            }

        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask

        left_child = self._build(X[left_mask], y[left_mask], feature_indices, feature_names, depth + 1)
        right_child = self._build(X[right_mask], y[right_mask], feature_indices, feature_names, depth + 1)

        return {
            "node_id": node_id,
            "is_leaf": False,
            "depth": depth,
            "n_samples": n_samples,
            "counts": [int(counts[0]), int(counts[1])],
            "gini": float(parent_gini),
            "gini_gain": float(best_gain),
            "gini_left": float(g_left),
            "gini_right": float(g_right),
            "n_left": int(n_left),
            "n_right": int(n_right),
            "feature_idx": int(best_feat),
            "feature_name": feature_names[best_feat],
            "threshold": float(best_thresh),
            "prediction": pred,
            "prob_1": prob_1,
            "left": left_child,
            "right": right_child,
            "split_candidates": candidates,
        }

    def predict_one_with_trace(self, x: np.ndarray) -> Tuple[int, float, List[int], List[str]]:
        node = self.root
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

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.zeros(X.shape[0], dtype=int)
        for i in range(X.shape[0]):
            preds[i], _, _, _ = self.predict_one_with_trace(X[i])
        return preds

    def predict_proba_1(self, X: np.ndarray) -> np.ndarray:
        probs = np.zeros(X.shape[0], dtype=float)
        for i in range(X.shape[0]):
            _, probs[i], _, _ = self.predict_one_with_trace(X[i])
        return probs


class RandomForestManual:
    """
    Random Forest tự cài bằng NumPy theo yêu cầu:
      1. Tạo mẫu bootstrap (lấy có hoàn lại N mẫu từ Train)
      2. Mỗi cây chọn ngẫu nhiên m thuộc tính gốc trong n cột (m < n)
      3. Dùng Gini & GiniGain để dựng từng cây quyết định
      4. Bỏ phiếu đa số (majority vote) qua k cây lẻ
    """

    def __init__(
        self,
        n_estimators: int = max(K_LIST),
        max_features: Optional[int] = None,
        max_depth: int = DEFAULT_MAX_DEPTH,
        min_samples_split: int = DEFAULT_MIN_SAMPLES_SPLIT,
        min_samples_leaf: int = DEFAULT_MIN_SAMPLES_LEAF,
        random_state: int = DEFAULT_SEED,
    ):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.trees: List[dict] = []
        self.feature_names: List[str] = []
        self.n_features = 0
        self.m_features = 0

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> "RandomForestManual":
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        self.n_features = n_features
        self.m_features = _normalize_m(n_features, self.max_features)
        self.feature_names = list(feature_names)
        self.trees = []

        for t_idx in range(self.n_estimators):
            boot = create_bootstrap(n_samples, rng)
            feat_idx = np.sort(rng.choice(n_features, size=self.m_features, replace=False))
            X_boot = X[boot["boot_idx"]]
            y_boot = y[boot["boot_idx"]]

            tree = DecisionTreeGini(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
            )
            tree.fit(X_boot, y_boot, feat_idx, self.feature_names)

            counts_boot = np.bincount(y_boot, minlength=2)
            self.trees.append({
                "tree_idx": t_idx,
                "tree": tree,
                "root": tree.root,
                "bootstrap": boot,
                "boot_counts": [int(counts_boot[0]), int(counts_boot[1])],
                "feature_indices": feat_idx,
                "feature_names": [self.feature_names[i] for i in feat_idx],
                "n_nodes": tree.n_nodes,
                "n_leaves": tree.n_leaves,
                "actual_depth": tree.actual_depth,
            })
        return self

    def predict_matrix(self, X: np.ndarray, k: Optional[int] = None) -> np.ndarray:
        """Ma trận dự đoán (k, n_samples) của k cây đầu tiên."""
        use_k = self.n_estimators if k is None else min(k, len(self.trees))
        mat = np.zeros((use_k, X.shape[0]), dtype=int)
        for i in range(use_k):
            mat[i] = self.trees[i]["tree"].predict(X)
        return mat

    def predict_with_k(self, X: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bỏ phiếu đa số trên k cây đầu tiên (k lẻ nên không hòa phiếu)."""
        mat = self.predict_matrix(X, k=k)
        votes_1 = np.sum(mat, axis=0)
        preds = (votes_1 > (k / 2.0)).astype(int)
        prob_1 = votes_1 / float(k)
        return preds, prob_1, mat

    def trace_sample(self, x: np.ndarray, k: int) -> dict:
        tree_traces = []
        votes_0 = 0
        votes_1 = 0
        for i in range(k):
            t_info = self.trees[i]
            pred, prob_leaf, path_ids, rules = t_info["tree"].predict_one_with_trace(x)
            if pred == 1:
                votes_1 += 1
            else:
                votes_0 += 1
            tree_traces.append({
                "tree_idx": i,
                "pred": pred,
                "prob_leaf": prob_leaf,
                "path_ids": path_ids,
                "rules": rules,
                "feature_names": t_info["feature_names"],
            })
        final_pred = 1 if votes_1 > votes_0 else 0
        return {
            "votes_0": votes_0,
            "votes_1": votes_1,
            "prob_1": votes_1 / float(k),
            "pred": final_pred,
            "tree_traces": tree_traces,
        }


# ==================== CHUYỂN ĐỔI CÂY SKLEARN ĐỂ VẼ TRỰC QUAN ====================

def sklearn_tree_to_node(estimator, feature_names: List[str]) -> Tuple[dict, int, int, int]:
    """Chuyển sklearn DecisionTreeClassifier thành cùng cấu trúc dict với DecisionTreeGini."""
    t = estimator.tree_
    n_leaves = 0
    max_d = 0

    def build(node_id: int, depth: int) -> dict:
        nonlocal n_leaves, max_d
        max_d = max(max_d, depth)
        n_samples = int(t.n_node_samples[node_id])
        val = t.value[node_id][0]
        # sklearn >= 1.4 có thể lưu tỷ lệ trong value khi weighted; nhân với n_samples nếu cần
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


def _collect_used_features(node: dict, out: set) -> None:
    if node["is_leaf"]:
        return
    out.add(int(node["feature_idx"]))
    _collect_used_features(node["left"], out)
    _collect_used_features(node["right"], out)


# ==================== QUY TRÌNH TRAIN -> VAL (CHỌN K) -> TEST (1 LẦN) ====================

def fit_and_validate(
    mode: str,
    dataset_key: str,
    max_features: Optional[int] = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
    n_demo: int = 3,
    random_state: int = DEFAULT_SEED,
) -> dict:
    """Giai đoạn 1 & 2: chỉ dùng Train và Validation để chọn số cây k lẻ tốt nhất (3,5,7,9)."""
    data = load_dataset(dataset_key)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    feat_names = data["feature_cols"]
    m_features = _normalize_m(data["n_features"], max_features)
    max_k = max(K_LIST)

    t0 = time.perf_counter()
    tuning_rows = []
    best_k = K_LIST[0]
    best_val_acc = -1.0

    if mode == "manual":
        forest = RandomForestManual(
            n_estimators=max_k,
            max_features=m_features,
            max_depth=max_depth,
            min_samples_split=DEFAULT_MIN_SAMPLES_SPLIT,
            min_samples_leaf=DEFAULT_MIN_SAMPLES_LEAF,
            random_state=random_state,
        )
        forest.fit(X_tr, y_tr, feat_names)
        train_ms = (time.perf_counter() - t0) * 1000

        t_val = time.perf_counter()
        val_mat = forest.predict_matrix(X_va, k=max_k)
        tr_mat = forest.predict_matrix(X_tr, k=max_k)

        for k in K_LIST:
            p_va = (np.sum(val_mat[:k], axis=0) > (k / 2.0)).astype(int)
            p_tr = (np.sum(tr_mat[:k], axis=0) > (k / 2.0)).astype(int)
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
        trees_info = forest.trees
        demo_traces = []
        for i in range(min(n_demo, len(X_va))):
            trc = forest.trace_sample(X_va[i], best_k)
            trc["val_idx"] = i
            trc["actual"] = int(y_va[i])
            trc["features"] = {feat_names[j]: float(X_va[i, j]) for j in range(len(feat_names))}
            demo_traces.append(trc)

        model = forest
        mode_name = "Random Forest Tự Cài (NumPy)"
        sk_models = None
    else:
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
        # Dựng danh sách cây để hiển thị trực quan từ mô hình max_k=9 (cùng seed)
        full_clf = sk_models[max_k]
        trees_info = []
        for idx, est in enumerate(full_clf.estimators_):
            root, n_nodes, n_leaves, act_depth = sklearn_tree_to_node(est, feat_names)
            used_f = set()
            _collect_used_features(root, used_f)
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

        # Trace trên mô hình best_k đã chọn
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
                _collect_used_features(root, used_f)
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

        mode_name = "Random Forest Thư Viện (Scikit-learn)"

    return {
        "mode": mode,
        "mode_name": mode_name,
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


def _cache_key(mode: str, dataset_key: str, m_features: int, max_depth: int, random_state: int) -> tuple:
    return (mode, dataset_key, m_features, max_depth, random_state)


def evaluate_test_once(val_bundle: dict) -> dict:
    """Giai đoạn 3: chạy Test đúng 1 lần duy nhất cho mỗi cấu hình rồi lưu cache."""
    ck = _cache_key(
        val_bundle["mode"],
        val_bundle["dataset_key"],
        val_bundle["m_features"],
        val_bundle["max_depth"],
        val_bundle["random_state"],
    )
    if ck in _TEST_CACHE:
        return _TEST_CACHE[ck]

    data = val_bundle["data"]
    X_te, y_te = data["X_test"], data["y_test"]
    best_k = val_bundle["best_k"]

    t0 = time.perf_counter()
    if val_bundle["mode"] == "manual":
        pred_te, prob_te, _ = val_bundle["model"].predict_with_k(X_te, k=best_k)
    else:
        clf = val_bundle["model"]
        pred_te = clf.predict(X_te)
        prob_te = clf.predict_proba(X_te)[:, 1]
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
    _TEST_CACHE[ck] = res
    return res


def get_match_rate(
    dataset_key: str,
    m_features: int,
    max_depth: int = DEFAULT_MAX_DEPTH,
    random_state: int = DEFAULT_SEED,
) -> Optional[float]:
    k_man = _cache_key("manual", dataset_key, m_features, max_depth, random_state)
    k_sk = _cache_key("sklearn", dataset_key, m_features, max_depth, random_state)
    if k_man in _TEST_CACHE and k_sk in _TEST_CACHE:
        return float(np.mean(_TEST_CACHE[k_man]["pred_test"] == _TEST_CACHE[k_sk]["pred_test"]) * 100)
    return None


def compare_manual_vs_sklearn(
    dataset_key: str,
    max_features: Optional[int] = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
    random_state: int = DEFAULT_SEED,
) -> dict:
    """Chạy song song bản tự cài và sklearn với cùng tham số để so sánh trực tiếp."""
    v_man = fit_and_validate("manual", dataset_key, max_features, max_depth, n_demo=1, random_state=random_state)
    t_man = evaluate_test_once(v_man)
    v_sk = fit_and_validate("sklearn", dataset_key, max_features, max_depth, n_demo=1, random_state=random_state)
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

    # So sánh thêm ở CÙNG một K = v_man["best_k"] để thấy công bằng nhất
    same_k = v_man["best_k"]
    sk_same_k_clf = v_sk["sk_models"][same_k]
    pred_sk_same_k = sk_same_k_clf.predict(v_man["data"]["X_test"])
    acc_sk_same_k = accuracy_score(v_man["data"]["y_test"], pred_sk_same_k) * 100
    match_same_k = float(np.mean(t_man["pred_test"] == pred_sk_same_k) * 100)

    return {
        "v_man": v_man,
        "t_man": t_man,
        "v_sk": v_sk,
        "t_sk": t_sk,
        "match_rate": match_rate,
        "same_k": same_k,
        "acc_sk_same_k": acc_sk_same_k,
        "match_same_k": match_same_k,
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


if __name__ == "__main__":
    print("=== SO SANH RANDOM FOREST TU CAI (NUMPY) VA SKLEARN ===")
    for key in DATASETS:
        res = compare_manual_vs_sklearn(key)
        print(f"\n--- Dataset: {DATASETS[key][0]} ---")
        print(res["k_compare_df"].to_string(index=False))
        print(res["summary_df"].to_string(index=False))
        print(
            f"Do khop du doan Test (Best K rieng): {res['match_rate']:.2f}% | "
            f"Cung K={res['same_k']}: Sklearn Test={res['acc_sk_same_k']:.2f}%, Khop={res['match_same_k']:.2f}%"
        )
