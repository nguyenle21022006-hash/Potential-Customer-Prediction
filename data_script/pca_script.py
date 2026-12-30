import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"

TARGET = "PurchaseStatus"
VARIANCE_THRESHOLD = 0.90

train_df = pd.read_csv(DATA_DIR / "train_scaled.csv")
val_df = pd.read_csv(DATA_DIR / "val_scaled.csv")
test_df = pd.read_csv(DATA_DIR / "test_scaled.csv")

feature_cols = [c for c in train_df.columns if c != TARGET]
X_train = train_df[feature_cols].to_numpy()
X_val = val_df[feature_cols].to_numpy()
X_test = test_df[feature_cols].to_numpy()

# Bước 5.2: Tính ma trận độ lệch và hiệp phương sai trên Train
mean_vec = np.mean(X_train, axis=0)
dev_train = X_train - mean_vec
dev_val = X_val - mean_vec
dev_test = X_test - mean_vec
cov_matrix = (1 / len(dev_train)) * np.dot(dev_train.T, dev_train)

# Bước 5.3: Tính trị riêng, vector riêng và chọn k chiều giữ >= 90% phương sai
eigvals, eigvecs = np.linalg.eigh(cov_matrix)
idx = np.argsort(eigvals)[::-1]
eigvals = np.maximum(eigvals[idx], 0.0)
eigvecs = eigvecs[:, idx]

cum_var = np.cumsum(eigvals) / np.sum(eigvals)
k_pca = int(np.argmax(cum_var >= VARIANCE_THRESHOLD) + 1)
eigvecs_k = eigvecs[:, :k_pca]

# Bước 5.4: Chiếu dữ liệu sang không gian k chiều
X_train_pca = np.dot(dev_train, eigvecs_k)
X_val_pca = np.dot(dev_val, eigvecs_k)
X_test_pca = np.dot(dev_test, eigvecs_k)

# Bước 5*: Đối chiếu với PCA của sklearn
pca_sk = PCA(n_components=k_pca, random_state=42)
pca_sk.fit(X_train)

pca_cols = [f"PC{i + 1}" for i in range(k_pca)]
for X_arr, y_part, name in [
    (X_train_pca, train_df[TARGET], "train_pca.csv"),
    (X_val_pca, val_df[TARGET], "val_pca.csv"),
    (X_test_pca, test_df[TARGET], "test_pca.csv"),
]:
    out = pd.DataFrame(X_arr, columns=pca_cols)
    out[TARGET] = y_part.to_numpy()
    out.to_csv(DATA_DIR / name, index=False)

print(f"Giữ {k_pca}/{len(feature_cols)} chiều (ngưỡng >= {VARIANCE_THRESHOLD * 100:.0f}% phương sai)")
print(f"Phương sai tích lũy tự cài : {cum_var[k_pca - 1] * 100:.2f}%")
print(f"Phương sai tích lũy sklearn: {pca_sk.explained_variance_ratio_.sum() * 100:.2f}%")
print(f"Đã lưu 3 file *_pca.csv tại: {DATA_DIR}")
