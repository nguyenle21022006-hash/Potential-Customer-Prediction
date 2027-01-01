from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import joblib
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
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
SPLIT_DIR = BASE_DIR / "split"
MODELS_DIR = BASE_DIR / "saved_models"
MODEL_SCHEMA_VERSION = 2

for sub in ("KNN", "logistic-regression", "RandomForest"):
    p = str(BASE_DIR / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import knn_manual as km
import knn_sklearn as ks
import logistic_regression_experiment as lre
import logistic_regression_manual as lrm
import logistic_regression_sklearn as lrs
import rf_manual as rfm
import rf_sklearn as rfs

TARGET = "PurchaseStatus"
CLASS_NAMES = ["Không mua (0)", "Có mua (1)"]

RAW_FEATURES = [
    "Age",
    "Gender",
    "AnnualIncome",
    "NumberOfPurchases",
    "ProductCategory",
    "TimeSpentOnWebsite",
    "LoyaltyProgram",
    "DiscountsAvailed",
]
NUM_COLS = ["Age", "AnnualIncome", "NumberOfPurchases", "TimeSpentOnWebsite", "DiscountsAvailed"]
CAT_COLS = ["Gender", "ProductCategory", "LoyaltyProgram"]
KEY_FEATURES = {
    "DiscountsAvailed",
    "LoyaltyProgram",
    "NumberOfPurchases",
    "TimeSpentOnWebsite",
    "AnnualIncome",
    "Age",
}
NOISE_FEATURES = {"Gender", "ProductCategory"}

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
_PREPROCESSOR = None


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
        pred_tr, prob_tr = km.predict_from_topk(tk_tr, y_tr, best_k)
        tk_va, _ = km.get_topk_neighbors(X_va, X_tr, metric=best_metric, max_k=best_k)
        pred_va, prob_va = km.predict_from_topk(tk_va, y_tr, best_k)
    else:
        model = vb["model"]
        pred_tr = model.predict(X_tr)
        prob_tr = model.predict_proba(X_tr)[:, 1]
        pred_va = model.predict(X_va)
        prob_va = model.predict_proba(X_va)[:, 1]
    return pred_tr, prob_tr, pred_va, prob_va


def _lr_train_val_preds(vb: dict):
    X_tr, _ = vb["data"]["train"]
    if vb["mode"] in ("manual", "minibatch"):
        prob_tr = lrm.sigmoid(X_tr @ vb["w"] + vb["b"])
        pred_tr = (prob_tr >= 0.5).astype(int)
    else:
        prob_tr = vb["model"].predict_proba(X_tr)[:, 1]
        pred_tr = vb["model"].predict(X_tr)
    return pred_tr, prob_tr, vb["val_pred"], vb["val_prob"]


def _rf_train_val_preds(vb: dict):
    data = vb["data"]
    X_tr, X_va = data["X_train"], data["X_val"]
    best_k = vb["best_k"]

    if vb["mode"] == "manual":
        pred_tr, prob_tr, _ = vb["model"].predict_with_k(X_tr, k=best_k)
        pred_va, prob_va, _ = vb["model"].predict_with_k(X_va, k=best_k)
    else:
        model = vb["model"]
        pred_tr = model.predict(X_tr)
        prob_tr = model.predict_proba(X_tr)[:, 1]
        pred_va = model.predict(X_va)
        prob_va = model.predict_proba(X_va)[:, 1]
    return pred_tr, prob_tr, pred_va, prob_va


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


def _tune_weighted_soft(y_va: np.ndarray, p_k: np.ndarray, p_l: np.ndarray, p_r: np.ndarray):
    # tìm trọng số (KNN:LR:RF) và ngưỡng phân loại hoàn toàn trên Validation
    best_cfg = (1, 1, 1, 0.5)
    best_score = -1.0
    for wk in (1, 2, 3, 4):
        for wl in (1, 2, 3):
            for wr in (1, 2, 3, 4, 5):
                s = float(wk + wl + wr)
                p = (wk * p_k + wl * p_l + wr * p_r) / s
                for thr in np.linspace(0.40, 0.60, 21):
                    pred = (p >= thr).astype(int)
                    score = accuracy_score(y_va, pred) + 0.01 * f1_score(y_va, pred, zero_division=0)
                    if score > best_score:
                        best_score = score
                        best_cfg = (wk, wl, wr, round(float(thr), 2))
    return best_cfg


def get_model_path(mode: str, preset_key: str) -> Path:
    return MODELS_DIR / f"ensemble_{mode}_{preset_key}.joblib"


def has_saved_model(mode: str, preset_key: str) -> bool:
    return get_model_path(mode, preset_key).exists()


def _reset_child_test_cache(mode: str, preset: dict):
    # xóa cache Test của các module con khi người dùng chủ động bấm Huấn luyện lại
    km._TEST_CACHE.pop((mode, preset["knn"]), None)
    lr_modes = ("manual", "minibatch") if mode == "manual" else ("sklearn",)
    for k in list(lrm._TEST_CACHE.keys()):
        if k[0] in lr_modes and k[1] == preset["lr"]:
            lrm._TEST_CACHE.pop(k, None)
    for k in list(rfm._TEST_CACHE.keys()):
        if k[0] == mode and k[1] == preset["rf"]:
            rfm._TEST_CACHE.pop(k, None)


# Chạy hoặc tải sẵn 3 mô hình đã lưu (KNN lưu X_train/y_train + K, Logistic lưu w/b, RF lưu các cây)
def run_ensemble(mode: str, preset_key: str, force_retrain: bool = False) -> dict:
    ck = (mode, preset_key)
    model_path = get_model_path(mode, preset_key)

    if not force_retrain and ck in _ENSEMBLE_CACHE:
        cached = _ENSEMBLE_CACHE[ck]
        cached["last_source"] = "ram"
        cached["last_load_ms"] = 0.0
        return cached

    if not force_retrain and model_path.exists():
        t_load = time.perf_counter()
        try:
            loaded = joblib.load(model_path)
            if isinstance(loaded, dict) and loaded.get("schema_version") == MODEL_SCHEMA_VERSION:
                loaded["last_source"] = "disk"
                loaded["last_load_ms"] = (time.perf_counter() - t_load) * 1000
                loaded["model_path"] = str(model_path)
                loaded["model_size_kb"] = model_path.stat().st_size / 1024.0
                _ENSEMBLE_CACHE[ck] = loaded
                return loaded
        except Exception:
            pass

    preset = DATASET_PRESETS[preset_key]
    if force_retrain:
        _reset_child_test_cache(mode, preset)

    t_all = time.perf_counter()
    k_ds, l_ds, r_ds = preset["knn"], preset["lr"], preset["rf"]

    if mode == "manual":
        kv = km.fit_and_validate_manual(k_ds, n_demo=1)
        kt = km.evaluate_test_once(kv)

        ld, lf = lrm.load_data(DATA_DIR, l_ds)
        lv = lre.fit_and_validate_minibatch(
            ld, lf, l_ds,
            learning_rate=lre.LEARNING_RATE,
            epochs=lre.EPOCHS,
            batch_size=lre.BATCH_SIZE,
            patience=lre.PATIENCE,
            seed=lre.SEED,
            n_demo=1,
        )
        lt = lrm.evaluate_test_once(lv)

        rv = rfm.fit_and_validate_manual(r_ds, n_demo=1)
        rt = rfm.evaluate_test_once(rv)
        mode_name = "Tự cài (Mini-batch LR)"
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

    k_tr, k_tr_pr, k_va, k_va_pr = _knn_train_val_preds(kv)
    l_tr, l_tr_pr, l_va, l_va_pr = _lr_train_val_preds(lv)
    r_tr, r_tr_pr, r_va, r_va_pr = _rf_train_val_preds(rv)

    # 1. Hard Voting (bỏ phiếu đa số >= 2/3)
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

    # 2. Weighted Soft Voting (tìm trọng số & ngưỡng trên Validation)
    wk, wl, wr, w_thr = _tune_weighted_soft(y_va, k_va_pr, l_va_pr, r_va_pr)
    w_sum = float(wk + wl + wr)
    t1 = time.perf_counter()
    ws_tr_pr = (wk * k_tr_pr + wl * l_tr_pr + wr * r_tr_pr) / w_sum
    ws_va_pr = (wk * k_va_pr + wl * l_va_pr + wr * r_va_pr) / w_sum
    ws_te_pr = (wk * kt["prob_test"] + wl * lt["prob_test"] + wr * rt["prob_test"]) / w_sum
    ws_pred_tr = (ws_tr_pr >= w_thr).astype(int)
    ws_pred_va = (ws_va_pr >= w_thr).astype(int)
    ws_pred_te = (ws_te_pr >= w_thr).astype(int)
    ws_ms = (time.perf_counter() - t1) * 1000 + kt["test_ms"] + lt["test_ms"] + rt["test_ms"]
    ws_test = _build_metrics(y_te, ws_pred_te, ws_te_pr, ws_ms)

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
                f"MB+ES bs={lv['batch_size']}, ep={lv['best_epoch']}/{lv['epochs_run']} ({l_ds})"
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
            "name": "Hard Voting",
            "config": "Bỏ phiếu đa số (>= 2/3)",
            "train_acc": accuracy_score(y_tr, ens_pred_tr) * 100,
            "val_acc": accuracy_score(y_va, ens_pred_va) * 100,
            "test": ens_test,
            "val_bundle": None,
        },
        "wsoft": {
            "name": "Weighted Soft",
            "config": f"w={wk}:{wl}:{wr}, ngưỡng={w_thr:.2f} (Val)",
            "weights": (wk, wl, wr),
            "threshold": w_thr,
            "train_acc": accuracy_score(y_tr, ws_pred_tr) * 100,
            "val_acc": accuracy_score(y_va, ws_pred_va) * 100,
            "test": ws_test,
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
        "schema_version": MODEL_SCHEMA_VERSION,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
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

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)

    bundle["last_source"] = "trained"
    bundle["last_load_ms"] = (time.perf_counter() - t_all) * 1000
    bundle["model_path"] = str(model_path)
    bundle["model_size_kb"] = model_path.stat().st_size / 1024.0
    _ENSEMBLE_CACHE[ck] = bundle
    return bundle


def get_cached_match_rates(preset_key: str) -> Dict[str, Optional[float]]:
    man = _ENSEMBLE_CACHE.get(("manual", preset_key))
    sk = _ENSEMBLE_CACHE.get(("sklearn", preset_key))
    out: Dict[str, Optional[float]] = {k: None for k in ("knn", "lr", "rf", "voting", "wsoft")}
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


# Pipeline tiền xử lý fit hoàn toàn trên tập Train để suy luận cho khách hàng mới
class InferencePreprocessor:
    def __init__(self):
        train_raw = pd.read_csv(SPLIT_DIR / "train.csv")

        # 1. Median/mode trên Train
        self.fill_values: Dict[str, float] = {}
        self.fill_kind: Dict[str, str] = {}
        for col in NUM_COLS:
            val = float(train_raw[col].median())
            self.fill_values[col] = val
            self.fill_kind[col] = "median Train"
            train_raw[col] = train_raw[col].fillna(val)
        for col in CAT_COLS:
            val = float(train_raw[col].mode(dropna=True).iloc[0])
            self.fill_values[col] = val
            self.fill_kind[col] = "mode Train"
            train_raw[col] = train_raw[col].fillna(val)

        train_clean = train_raw.drop_duplicates(keep="first").reset_index(drop=True)

        # 2. Ngưỡng IQR trên Train
        self.iqr_bounds: Dict[str, Tuple[float, float]] = {}
        for col in NUM_COLS:
            q1 = float(train_clean[col].quantile(0.25))
            q3 = float(train_clean[col].quantile(0.75))
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            self.iqr_bounds[col] = (low, high)
            train_clean[col] = np.clip(train_clean[col], low, high)

        self.clean_cols = [c for c in train_clean.columns if c != TARGET]

        # 3. One-Hot Encoding theo tập Train
        X_enc = pd.get_dummies(
            train_clean[self.clean_cols], columns=["ProductCategory"], dtype=int
        )
        self.encoded_cols = X_enc.columns.tolist()

        # 4. StandardScaler cho bộ gốc
        self.scaler_base = StandardScaler()
        X_scaled = self.scaler_base.fit_transform(X_enc)

        # 5. PCA tự cài fit trên Train scaled (giữ >= 90% phương sai)
        self.pca_mean = np.mean(X_scaled, axis=0)
        dev = X_scaled - self.pca_mean
        cov = (1.0 / len(dev)) * np.dot(dev.T, dev)
        eigvals, eigvecs = np.linalg.eigh(cov)
        idx = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[idx], 0.0)
        eigvecs = eigvecs[:, idx]
        cum_var = np.cumsum(eigvals) / np.sum(eigvals)
        k_pca = int(np.argmax(cum_var >= 0.90) + 1)
        self.pca_eigvecs_k = eigvecs[:, :k_pca]

        # 6. Feature Engineering + StandardScaler cho bộ FE
        tr_fe_df = pd.read_csv(DATA_DIR / "train_fe.csv")
        self.fe_cols = [c for c in tr_fe_df.columns if c != TARGET]
        self.scaler_fe = StandardScaler()
        self.scaler_fe.fit(tr_fe_df[self.fe_cols])

    def _add_fe_cols(self, enc_df: pd.DataFrame) -> pd.DataFrame:
        df_fe = enc_df.copy()
        df_fe["EngagementScore"] = df_fe["TimeSpentOnWebsite"] * df_fe["NumberOfPurchases"]
        df_fe["Loyalty_x_Discount"] = df_fe["LoyaltyProgram"] * df_fe["DiscountsAvailed"]
        df_fe["Income_x_Time"] = (df_fe["AnnualIncome"] / 10000.0) * df_fe["TimeSpentOnWebsite"]
        df_fe["IncomePerAge"] = df_fe["AnnualIncome"] / np.maximum(df_fe["Age"], 1.0)
        return df_fe[self.fe_cols]

    def transform_df(self, raw_df: pd.DataFrame) -> dict:
        work = pd.DataFrame(index=range(len(raw_df)))
        missing_per_row: List[List[Tuple[str, float, str]]] = [[] for _ in range(len(raw_df))]

        for col in RAW_FEATURES:
            if col in raw_df.columns:
                vals = pd.to_numeric(raw_df[col], errors="coerce")
            else:
                vals = pd.Series([np.nan] * len(raw_df), dtype=float)

            is_na = vals.isna().to_numpy()
            fill_v = self.fill_values[col]
            fill_k = self.fill_kind[col]
            for i in np.flatnonzero(is_na):
                missing_per_row[int(i)].append((col, fill_v, fill_k))
            work[col] = vals.fillna(fill_v).astype(float)

        # ép kiểu nguyên cho biến phân loại
        for col in CAT_COLS:
            work[col] = np.round(work[col]).astype(int)

        # cắt ngoại lệ theo IQR của Train
        for col in NUM_COLS:
            low, high = self.iqr_bounds[col]
            work[col] = np.clip(work[col], low, high)

        X_clean = work[self.clean_cols].to_numpy(dtype=float)

        X_enc_df = pd.get_dummies(work[self.clean_cols], columns=["ProductCategory"], dtype=int).reindex(
            columns=self.encoded_cols, fill_value=0
        )
        X_encoded = X_enc_df.to_numpy(dtype=float)
        X_scaled = self.scaler_base.transform(X_enc_df)
        X_pca = np.dot(X_scaled - self.pca_mean, self.pca_eigvecs_k)

        X_fe_df = self._add_fe_cols(X_enc_df)
        X_fe = X_fe_df.to_numpy(dtype=float)
        X_fe_scaled = self.scaler_fe.transform(X_fe_df)

        return {
            "clean": X_clean,
            "encoded": X_encoded,
            "scaled": X_scaled,
            "pca": X_pca,
            "fe": X_fe,
            "fe_scaled": X_fe_scaled,
            "filled_df": work,
            "missing_per_row": missing_per_row,
        }


def get_preprocessor(force_refit: bool = False) -> InferencePreprocessor:
    global _PREPROCESSOR
    prep_path = MODELS_DIR / "preprocessor.joblib"

    if not force_refit and _PREPROCESSOR is not None:
        return _PREPROCESSOR

    if not force_refit and prep_path.exists():
        try:
            loaded = joblib.load(prep_path)
            if isinstance(loaded, InferencePreprocessor):
                _PREPROCESSOR = loaded
                return _PREPROCESSOR
        except Exception:
            pass

    _PREPROCESSOR = InferencePreprocessor()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(_PREPROCESSOR, prep_path, compress=3)
    return _PREPROCESSOR


def _marketing_advice(prob: float, missing_key_count: int) -> Tuple[str, str]:
    if missing_key_count >= 3:
        extra = " (Cần thu thập thêm thông tin vì đang thiếu nhiều trường quan trọng)"
    else:
        extra = ""
    if prob >= 0.75:
        return "Tiềm năng cao", "Ưu tiên tư vấn chốt đơn / upsell sản phẩm phù hợp." + extra
    if prob >= 0.45:
        return "Cần kích cầu", "Gửi mã giảm giá mục tiêu hoặc mời tham gia Loyalty Program." + extra
    return "Tiềm năng thấp", "Hạn chế chi ngân sách quảng cáo trực tiếp; tiếp tục theo dõi hành vi." + extra


def _reliability_level(missing_cols: List[str]) -> Tuple[str, int, int]:
    n_key = sum(1 for c in missing_cols if c in KEY_FEATURES)
    n_noise = sum(1 for c in missing_cols if c in NOISE_FEATURES)
    if n_key == 0:
        return "Cao", n_key, n_noise
    if n_key <= 2:
        return "Trung bình", n_key, n_noise
    return "Thấp (thiếu dữ liệu)", n_key, n_noise


def _predict_models_matrix(bundle: dict, mats: dict):
    preset = bundle["preset"]
    X_k = mats[preset["knn"]]
    X_l = mats[preset["lr"]]
    X_r = mats[preset["rf"]]

    kv = bundle["models"]["knn"]["val_bundle"]
    lv = bundle["models"]["lr"]["val_bundle"]
    rv = bundle["models"]["rf"]["val_bundle"]

    # KNN
    if bundle["mode"] == "manual":
        X_tr_k, y_tr_k = kv["data"]["X_train"], kv["data"]["y_train"]
        tk_idx, tk_dist = km.get_topk_neighbors(X_k, X_tr_k, metric=kv["best_metric"], max_k=kv["best_k"])
        pred_k, prob_k = km.predict_from_topk(tk_idx, y_tr_k, kv["best_k"])
    else:
        clf_k = kv["model"]
        pred_k = clf_k.predict(X_k)
        prob_k = clf_k.predict_proba(X_k)[:, 1]
        tk_dist, tk_idx = clf_k.kneighbors(X_k)

    # Logistic Regression
    if bundle["mode"] == "manual":
        z_l = X_l @ lv["w"] + lv["b"]
        prob_l = lrm.sigmoid(z_l)
        pred_l = (prob_l >= 0.5).astype(int)
    else:
        clf_l = lv["model"]
        pred_l = clf_l.predict(X_l)
        prob_l = clf_l.predict_proba(X_l)[:, 1]
        z_l = X_l @ lv["w"] + lv["b"]

    # Random Forest
    if bundle["mode"] == "manual":
        pred_r, prob_r, rf_mat = rv["model"].predict_with_k(X_r, k=rv["best_k"])
        rf_votes_1 = np.sum(rf_mat, axis=0)
    else:
        clf_r = rv["model"]
        pred_r = clf_r.predict(X_r)
        prob_r = clf_r.predict_proba(X_r)[:, 1]
        rf_votes_1 = np.sum([est.predict(X_r) for est in clf_r.estimators_], axis=0).astype(int)

    return {
        "X_k": X_k, "X_l": X_l, "X_r": X_r,
        "pred_k": pred_k, "prob_k": prob_k, "tk_idx": tk_idx, "tk_dist": tk_dist,
        "pred_l": pred_l, "prob_l": prob_l, "z_l": z_l,
        "pred_r": pred_r, "prob_r": prob_r, "rf_votes_1": rf_votes_1,
    }


def predict_single_customer(bundle: dict, raw_input: Dict[str, Optional[float]]) -> dict:
    prep = get_preprocessor()
    df_one = pd.DataFrame([raw_input])
    mats = prep.transform_df(df_one)
    out = _predict_models_matrix(bundle, mats)

    pk, prk = int(out["pred_k"][0]), float(out["prob_k"][0])
    pl, prl = int(out["pred_l"][0]), float(out["prob_l"][0])
    pr, prr = int(out["pred_r"][0]), float(out["prob_r"][0])

    v1 = pk + pl + pr
    v0 = 3 - v1
    pred_hard = 1 if v1 >= 2 else 0
    prob_avg = (prk + prl + prr) / 3.0

    wk, wl, wr = bundle["models"]["wsoft"]["weights"]
    w_thr = bundle["models"]["wsoft"]["threshold"]
    prob_wsoft = (wk * prk + wl * prl + wr * prr) / float(wk + wl + wr)
    pred_wsoft = 1 if prob_wsoft >= w_thr else 0

    # giải thích từng mô hình
    kv = bundle["models"]["knn"]["val_bundle"]
    lv = bundle["models"]["lr"]["val_bundle"]
    rv = bundle["models"]["rf"]["val_bundle"]

    nb_labels = kv["data"]["y_train"][out["tk_idx"][0]]
    nb_buy = int(np.sum(nb_labels == 1))
    min_dist = float(out["tk_dist"][0][0])
    exp_knn = f"{nb_buy}/{kv['best_k']} khách giống nhất trong Train đã mua (khoảng cách gần nhất = {min_dist:.2f})"

    contribs = out["X_l"][0] * lv["w"]
    feats_l = lv["features"]
    top_idx = np.argsort(np.abs(contribs))[::-1][:3]
    top_parts = [f"{feats_l[i]} ({contribs[i]:+.2f})" for i in top_idx]
    exp_lr = f"z = {float(out['z_l'][0]):+.2f} | Tác động mạnh nhất: " + ", ".join(top_parts)

    rf_v1 = int(out["rf_votes_1"][0])
    exp_rf = f"{rf_v1}/{rv['best_k']} cây quyết định bỏ phiếu Có mua (P = {prr * 100:.1f}%)"

    missing_entries = mats["missing_per_row"][0]
    missing_cols = [c for c, _, _ in missing_entries]
    rel_label, n_key_miss, n_noise_miss = _reliability_level(missing_cols)
    segment, advice = _marketing_advice(prob_avg, n_key_miss)

    return {
        "pred_knn": pk, "prob_knn": prk, "exp_knn": exp_knn,
        "pred_lr": pl, "prob_lr": prl, "exp_lr": exp_lr,
        "pred_rf": pr, "prob_rf": prr, "exp_rf": exp_rf,
        "votes_0": v0, "votes_1": v1,
        "pred_hard": pred_hard, "prob_avg": prob_avg,
        "pred_wsoft": pred_wsoft, "prob_wsoft": prob_wsoft,
        "wsoft_cfg": f"w={wk}:{wl}:{wr}, t={w_thr:.2f}",
        "missing_entries": missing_entries,
        "n_missing": len(missing_entries),
        "n_filled": len(RAW_FEATURES) - len(missing_entries),
        "n_key_missing": n_key_miss,
        "n_noise_missing": n_noise_miss,
        "reliability": rel_label,
        "segment": segment,
        "advice": advice,
    }


def predict_batch_csv(bundle: dict, csv_path: Path) -> Tuple[pd.DataFrame, dict]:
    raw_df = pd.read_csv(csv_path)
    prep = get_preprocessor()
    mats = prep.transform_df(raw_df)
    out = _predict_models_matrix(bundle, mats)

    votes_1 = out["pred_k"] + out["pred_l"] + out["pred_r"]
    pred_hard = (votes_1 >= 2).astype(int)
    prob_avg = (out["prob_k"] + out["prob_l"] + out["prob_r"]) / 3.0

    res_df = raw_df.copy()
    miss_counts = [len(m) for m in mats["missing_per_row"]]
    rels = []
    segs = []
    for i in range(len(raw_df)):
        m_cols = [c for c, _, _ in mats["missing_per_row"][i]]
        rel, n_key, _ = _reliability_level(m_cols)
        seg, _ = _marketing_advice(float(prob_avg[i]), n_key)
        rels.append(rel)
        segs.append(seg)

    res_df["SoOThieu"] = miss_counts
    res_df["KNN_Pred"] = out["pred_k"]
    res_df["LR_Pred"] = out["pred_l"]
    res_df["RF_Pred"] = out["pred_r"]
    res_df["Voting_Pred"] = pred_hard
    res_df["XacSuatMua_%"] = np.round(prob_avg * 100, 2)
    res_df["DoTinCay"] = rels
    res_df["PhanTang"] = segs

    summary = {
        "n_rows": int(len(raw_df)),
        "n_buy": int(np.sum(pred_hard == 1)),
        "n_not_buy": int(np.sum(pred_hard == 0)),
        "n_rows_with_missing": int(sum(1 for c in miss_counts if c > 0)),
        "has_actual": TARGET in raw_df.columns and raw_df[TARGET].notna().all(),
        "acc": None,
    }
    if summary["has_actual"]:
        y_true = pd.to_numeric(raw_df[TARGET], errors="coerce").astype(int).to_numpy()
        summary["acc"] = float(accuracy_score(y_true, pred_hard) * 100)

    return res_df, summary
