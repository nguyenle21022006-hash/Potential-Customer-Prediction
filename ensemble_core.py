from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
SPLIT_DIR = BASE_DIR / "split"

for sub in ("KNN", "logistic-regression", "RandomForest"):
    p = str(BASE_DIR / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import knn_manual as km
import knn_sklearn as ks
import logistic_regression_manual as lrm
import logistic_regression_sklearn as lrs
import rf_manual as rfm
import rf_sklearn as rfs

CLASS_NAMES = ["Không mua (0)", "Có mua (1)"]

# ánh xạ bộ dữ liệu đồng bộ giữa 3 thuật toán
DATASET_PRESETS = {
    "fe": {
        "label": "Feature Engineering (FE)",
        "short": "Feature Engineering",
        "knn": "fe_scaled",
        "lr": "fe_scaled",
        "rf": "fe",
    },
    "base": {
        "label": "Dữ liệu gốc (Scaled / One-Hot)",
        "short": "Dữ liệu gốc",
        "knn": "scaled",
        "lr": "scaled",
        "rf": "encoded",
    },
    "pca": {
        "label": "PCA & Clean (10 chiều / Clean)",
        "short": "PCA / Clean",
        "knn": "pca",
        "lr": "pca",
        "rf": "clean",
    },
}

CHILD_APPS = {
    "eda": ("Mở EDA", BASE_DIR / "data_script" / "EDA_script.py"),
    "knn": ("Mở KNN", BASE_DIR / "KNN" / "knn_gui.py"),
    "lr": ("Mở Logistic", BASE_DIR / "logistic-regression" / "logistic_regression_gui.py"),
    "rf": ("Mở Random Forest", BASE_DIR / "RandomForest" / "rf_gui.py"),
}

_ENSEMBLE_CACHE: Dict[tuple, dict] = {}
_RAW_TEST_DF: Optional[pd.DataFrame] = None


def get_raw_test_df() -> pd.DataFrame:
    global _RAW_TEST_DF
    if _RAW_TEST_DF is None:
        path = SPLIT_DIR / "test.csv"
        _RAW_TEST_DF = pd.read_csv(path) if path.exists() else pd.DataFrame()
    return _RAW_TEST_DF


def _knn_train_val_preds(vb: dict):
    data = vb["data"]
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va = data["X_val"]
    best_k, best_metric = vb["best_k"], vb["best_metric"]

    if vb["mode"] == "manual":
        tk_tr, _ = km.get_topk_neighbors(X_tr, X_tr, metric=best_metric, max_k=best_k)
        pred_tr, _ = km.predict_from_topk(tk_tr, y_tr, best_k)
        tk_va, _ = km.get_topk_neighbors(X_va, X_tr, metric=best_metric, max_k=best_k)
        pred_va, prob_va = km.predict_from_topk(tk_va, y_tr, best_k)
    else:
        model = vb["model"]
        pred_tr = model.predict(X_tr)
        pred_va = model.predict(X_va)
        prob_va = model.predict_proba(X_va)[:, 1]
    return pred_tr, pred_va, prob_va


def _lr_train_val_preds(vb: dict):
    X_tr, _ = vb["data"]["train"]
    if vb["mode"] == "manual":
        prob_tr = lrm.sigmoid(X_tr @ vb["w"] + vb["b"])
        pred_tr = (prob_tr >= 0.5).astype(int)
    else:
        pred_tr = vb["model"].predict(X_tr)
    return pred_tr, vb["val_pred"], vb["val_prob"]


def _rf_train_val_preds(vb: dict):
    data = vb["data"]
    X_tr, X_va = data["X_train"], data["X_val"]
    best_k = vb["best_k"]

    if vb["mode"] == "manual":
        pred_tr, _, _ = vb["model"].predict_with_k(X_tr, k=best_k)
        pred_va, prob_va, _ = vb["model"].predict_with_k(X_va, k=best_k)
    else:
        model = vb["model"]
        pred_tr = model.predict(X_tr)
        pred_va = model.predict(X_va)
        prob_va = model.predict_proba(X_va)[:, 1]
    return pred_tr, pred_va, prob_va


def _build_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, test_ms: float) -> dict:
    return {
        "pred_test": y_pred,
        "prob_test": y_prob,
        "test_acc": accuracy_score(y_true, y_pred) * 100,
        "precision": precision_score(y_true, y_pred, zero_division=0) * 100,
        "recall": recall_score(y_true, y_pred, zero_division=0) * 100,
        "f1": f1_score(y_true, y_pred, zero_division=0) * 100,
        "cm": confusion_matrix(y_true, y_pred, labels=[0, 1]),
        "report": classification_report(
            y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0
        ),
        "test_ms": test_ms,
    }


# Chạy 3 mô hình từ các module con và tổng hợp bỏ phiếu đa số (Test chạy 1 lần/cấu hình)
def run_ensemble(mode: str, preset_key: str) -> dict:
    ck = (mode, preset_key)
    if ck in _ENSEMBLE_CACHE:
        return _ENSEMBLE_CACHE[ck]

    preset = DATASET_PRESETS[preset_key]
    k_ds, l_ds, r_ds = preset["knn"], preset["lr"], preset["rf"]

    if mode == "manual":
        kv = km.fit_and_validate_manual(k_ds, n_demo=1)
        kt = km.evaluate_test_once(kv)

        ld, lf = lrm.load_data(DATA_DIR, l_ds)
        lv = lrm.fit_and_validate_manual(ld, lf, l_ds, n_demo=1)
        lt = lrm.evaluate_test_once(lv)

        rv = rfm.fit_and_validate_manual(r_ds, n_demo=1)
        rt = rfm.evaluate_test_once(rv)
        mode_name = "Tự cài (From Scratch)"
    elif mode == "sklearn":
        kv = ks.fit_and_validate_sklearn(k_ds, n_demo=1)
        kt = km.evaluate_test_once(kv)

        ld, lf = lrm.load_data(DATA_DIR, l_ds)
        lv = lrs.fit_and_validate_sklearn(ld, lf, l_ds, n_demo=1)
        lt = lrm.evaluate_test_once(lv)

        rv = rfs.fit_and_validate_sklearn(r_ds, n_demo=1)
        rt = rfm.evaluate_test_once(rv)
        mode_name = "Thư viện (Scikit-learn)"
    else:
        raise ValueError(f"Mode không hợp lệ: {mode}")

    y_tr = kv["data"]["y_train"]
    y_va = kv["data"]["y_val"]
    y_te = kv["data"]["y_test"]

    k_tr, k_va, _ = _knn_train_val_preds(kv)
    l_tr, l_va, _ = _lr_train_val_preds(lv)
    r_tr, r_va, _ = _rf_train_val_preds(rv)

    # bỏ phiếu đa số (Hard Voting: >= 2/3 mô hình dự đoán lớp 1)
    t0 = time.perf_counter()
    tr_votes = k_tr + l_tr + r_tr
    va_votes = k_va + l_va + r_va
    te_votes = kt["pred_test"] + lt["pred_test"] + rt["pred_test"]

    ens_pred_tr = (tr_votes >= 2).astype(int)
    ens_pred_va = (va_votes >= 2).astype(int)
    ens_pred_te = (te_votes >= 2).astype(int)
    ens_prob_te = (kt["prob_test"] + lt["prob_test"] + rt["prob_test"]) / 3.0
    ens_ms = (time.perf_counter() - t0) * 1000 + kt["test_ms"] + lt["test_ms"] + rt["test_ms"]

    ens_test = _build_metrics(y_te, ens_pred_te, ens_prob_te, ens_ms)

    models = {
        "knn": {
            "name": "KNN",
            "config": f"{kv['best_metric']}, K={kv['best_k']} ({k_ds})",
            "train_acc": accuracy_score(y_tr, k_tr) * 100,
            "val_acc": kv["val_acc"],
            "test": kt,
            "val_bundle": kv,
        },
        "lr": {
            "name": "Logistic Regression",
            "config": (
                f"lr={lv['learning_rate']}, ep={lv['best_epoch']} ({l_ds})"
                if mode == "manual"
                else f"lbfgs, iter={lv['best_epoch']} ({l_ds})"
            ),
            "train_acc": accuracy_score(y_tr, l_tr) * 100,
            "val_acc": lv["val_acc"],
            "test": lt,
            "val_bundle": lv,
        },
        "rf": {
            "name": "Random Forest",
            "config": f"K={rv['best_k']}, m={rv['m_features']}, d={rv['max_depth']} ({r_ds})",
            "train_acc": accuracy_score(y_tr, r_tr) * 100,
            "val_acc": rv["val_acc"],
            "test": rt,
            "val_bundle": rv,
        },
        "voting": {
            "name": "Voting Ensemble",
            "config": "Bỏ phiếu đa số (>= 2/3)",
            "train_acc": accuracy_score(y_tr, ens_pred_tr) * 100,
            "val_acc": accuracy_score(y_va, ens_pred_va) * 100,
            "test": ens_test,
            "val_bundle": None,
        },
    }

    # thống kê đồng thuận trên tập Test
    unanimous_mask = (te_votes == 0) | (te_votes == 3)
    split_mask = ~unanimous_mask
    correct_mask = ens_pred_te == y_te

    consensus = {
        "n_total": int(len(y_te)),
        "n_unanimous": int(np.sum(unanimous_mask)),
        "n_unanimous_ok": int(np.sum(unanimous_mask & correct_mask)),
        "n_unanimous_err": int(np.sum(unanimous_mask & ~correct_mask)),
        "n_split": int(np.sum(split_mask)),
        "n_split_ok": int(np.sum(split_mask & correct_mask)),
        "n_split_err": int(np.sum(split_mask & ~correct_mask)),
        "unanimous_rate": float(np.mean(unanimous_mask) * 100),
        "split_acc": (
            float(np.mean(correct_mask[split_mask]) * 100) if np.any(split_mask) else 0.0
        ),
        "unanimous_acc": (
            float(np.mean(correct_mask[unanimous_mask]) * 100) if np.any(unanimous_mask) else 0.0
        ),
    }

    # bảng chi tiết từng mẫu trên tập Test
    raw_te = get_raw_test_df()
    sample_rows = []
    for i in range(len(y_te)):
        pk = int(kt["pred_test"][i])
        pl = int(lt["pred_test"][i])
        pr = int(rt["pred_test"][i])
        v1 = pk + pl + pr
        v0 = 3 - v1
        pe = int(ens_pred_te[i])
        yt = int(y_te[i])
        row = {
            "idx": i,
            "pred_knn": pk,
            "pred_lr": pl,
            "pred_rf": pr,
            "prob_knn": float(kt["prob_test"][i]),
            "prob_lr": float(lt["prob_test"][i]),
            "prob_rf": float(rt["prob_test"][i]),
            "prob_avg": float(ens_prob_te[i]),
            "votes_0": v0,
            "votes_1": v1,
            "unanimous": (v1 == 0 or v1 == 3),
            "pred_ens": pe,
            "actual": yt,
            "correct": (pe == yt),
        }
        if not raw_te.empty and i < len(raw_te):
            r = raw_te.iloc[i]
            row["raw_summary"] = (
                f"Tuổi={r['Age']:.0f} | Thu nhập={r['AnnualIncome']:,.0f} | "
                f"Số lần mua={r['NumberOfPurchases']:.0f} | Web={r['TimeSpentOnWebsite']:.1f}p | "
                f"Loyalty={int(r['LoyaltyProgram'])} | Giảm giá={r['DiscountsAvailed']:.0f}"
            )
        else:
            row["raw_summary"] = ""
        sample_rows.append(row)

    bundle = {
        "mode": mode,
        "mode_name": mode_name,
        "preset_key": preset_key,
        "preset": preset,
        "y_test": y_te,
        "models": models,
        "consensus": consensus,
        "sample_rows": sample_rows,
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "n_test": int(len(y_te)),
    }
    _ENSEMBLE_CACHE[ck] = bundle
    return bundle


def get_cached_match_rates(preset_key: str) -> Dict[str, Optional[float]]:
    man = _ENSEMBLE_CACHE.get(("manual", preset_key))
    sk = _ENSEMBLE_CACHE.get(("sklearn", preset_key))
    out: Dict[str, Optional[float]] = {k: None for k in ("knn", "lr", "rf", "voting")}
    if man is None or sk is None:
        return out
    for k in out:
        p1 = man["models"][k]["test"]["pred_test"]
        p2 = sk["models"][k]["test"]["pred_test"]
        out[k] = float(np.mean(p1 == p2) * 100)
    return out


def get_both_modes(preset_key: str):
    man = run_ensemble("manual", preset_key)
    sk = run_ensemble("sklearn", preset_key)
    matches = get_cached_match_rates(preset_key)
    return man, sk, matches
