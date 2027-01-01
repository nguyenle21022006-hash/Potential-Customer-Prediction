<div align="center">

# Potential Customer Prediction

**Dự đoán khả năng mua hàng của khách hàng sử dụng Machine Learning (From Scratch & Scikit-learn)**

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-From%20Scratch-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Verification-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Pipeline-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib%20%2B%20Tkinter-Interactive%20GUI-11557C?style=for-the-badge)](https://matplotlib.org/)


</div>

---

## Mục lục

- [1. Tổng quan bài toán](#1-tổng-quan-bài-toán)
- [2. Thành viên nhóm](#2-thành-viên-nhóm)
- [3. Quy trình thực hiện (Pipeline)](#3-quy-trình-thực-hiện-pipeline)
- [4. Bộ dữ liệu & EDA](#4-bộ-dữ-liệu--eda)
- [5. Cấu trúc thư mục](#5-cấu-trúc-thư-mục)
- [6. Kết quả thực nghiệm](#6-kết-quả-thực-nghiệm)
- [7. Cài đặt & Hướng dẫn chạy](#7-cài-đặt--hướng-dẫn-chạy)
- [8. Đối chiếu tính tay trên Google Colab](#8-đối-chiếu-tính-tay-trên-google-colab)

---

## 1. Tổng quan bài toán

Dự án giải quyết bài toán **phân loại nhị phân (Binary Classification)** nhằm dự đoán liệu một khách hàng có mua hàng hay không (`PurchaseStatus`: `0` — Không mua, `1` — Có mua) dựa trên thông tin nhân khẩu học và hành vi tương tác trên website.

### Điểm nổi bật của dự án
- **Chống rò rỉ dữ liệu nghiêm ngặt (Zero Data Leakage)**: Chia tập `70% Train / 15% Validation / 15% Test` (stratify) trước khi thực hiện mọi bước tiền xử lý; toàn bộ thống kê (`median`, `mode`, ngưỡng `IQR`, `StandardScaler`, `PCA`, `ANOVA F-score`) chỉ fit trên tập `Train`.
- **Nguyên tắc đánh giá chuẩn**: Tập `Validation` dùng để chọn siêu tham số (`K`, công thức khoảng cách, `best_epoch`, số cây) và minh họa trực quan; tập `Test` chỉ chạy **đúng 1 lần duy nhất** (có cache) ở bước đánh giá cuối cùng.
- **Tự cài đặt từ đầu (From Scratch) + Đối chiếu Scikit-learn**: Cả 3 thuật toán đều được cài đặt thủ công bằng `NumPy` và đối chiếu trực tiếp kết quả với `scikit-learn`.
- **Giao diện tương tác đồng bộ**: 4 ứng dụng desktop (`Tkinter` + `Matplotlib`) cho phép quan sát EDA và theo dõi trực quan từng giai đoạn `Train → Validation → Test` của từng mô hình.

---

## 2. Thành viên nhóm

| STT | Họ và tên | MSSV | Vai trò & Đóng góp chính |
|:---:|---|:---:|---|
| 1 | **Nguyễn Phước Thọ** | `24110343` | Pipeline dữ liệu (EDA, Split, Preprocess, Encode, Scale, PCA, Feature Engineering), **K-Nearest Neighbors (KNN)**, Notebook đối chiếu chạy tay |
| 2 | **Nguyễn Lê Anh Tuấn** | `24110371` | **Logistic Regression** (Gradient Descent tự cài, đối chiếu Scikit-learn, giao diện trực quan) |
| 3 | **Trần Tiến Đạt** | `24110198` | **Random Forest** (Bootstrap, Gini/GiniGain, dựng cây tự cài, đối chiếu Scikit-learn, giao diện vẽ cây quyết định) |

---

## 3. Quy trình thực hiện (Pipeline)

```mermaid
flowchart LR
    A["raw/customer_purchase_data.csv<br/>(1.500 dòng x 9 cột)"] --> B["1. EDA<br/>(EDA_script.py)"]
    A --> C["2. Chia tập 70/15/15<br/>(split_script.py)"]
    C --> D["3. Làm sạch & IQR<br/>(preprocess_script.py)"]
    D --> E["4. One-Hot Encode<br/>(encode_script.py)"]
    E --> F["5a. StandardScaler<br/>(scale_script.py)"]
    F --> G["5b. PCA >= 90% var<br/>(pca_script.py)"]
    E --> H["6. Feature Engineering<br/>& ANOVA p < 0.05"]
    H --> I["dataset/*_fe.csv<br/>(Chưa scale)"]
    H --> J["dataset/*_fe_scaled.csv<br/>(Đã scale)"]
    I --> RF["Random Forest<br/>(NumPy & Sklearn)"]
    F --> KNN["KNN<br/>(NumPy & Sklearn)"]
    G --> KNN
    J --> KNN
    F --> LR["Logistic Regression<br/>(NumPy & Sklearn)"]
    G --> LR
    J --> LR
```

---

## 4. Bộ dữ liệu & EDA

Bộ dữ liệu [`raw/customer_purchase_data.csv`](raw/customer_purchase_data.csv) gồm **1.500 bản ghi** và **9 cột** (`0` giá trị thiếu, `53` dòng trùng trên tập `Train` được loại bỏ ở bước tiền xử lý):

| Cột | Kiểu | Mô tả | Ghi chú tiền xử lý |
|---|---:|---|---|
| `Age` | `int64` | Độ tuổi khách hàng (`18–70`) | Cột số, kiểm tra IQR |
| `Gender` | `int64` | Giới tính (`0`, `1`) | Đã nhị phân (`p = 0.90` → loại ở FE) |
| `AnnualIncome` | `float64` | Thu nhập hàng năm (`20,001–149,785`) | Cột số, kiểm tra IQR |
| `NumberOfPurchases` | `int64` | Số lần mua hàng (`0–20`) | Cột số, kiểm tra IQR |
| `ProductCategory` | `int64` | Danh mục sản phẩm (`0–4`) | One-Hot Encoding (`p >= 0.49` → loại ở FE) |
| `TimeSpentOnWebsite` | `float64` | Thời gian trên website (`1.04–59.99` phút) | Cột số, kiểm tra IQR |
| `LoyaltyProgram` | `int64` | Khách hàng thân thiết (`0`, `1`) | Đã nhị phân |
| `DiscountsAvailed` | `int64` | Số mã giảm giá đã dùng (`0–5`) | Cột số, kiểm tra IQR |
| `PurchaseStatus` | `int64` | **Nhãn mục tiêu** (`0`: 56.8%, `1`: 43.2%) | Stratify khi chia tập |

### Kỹ thuật đặc trưng (Feature Engineering & Feature Selection)
Tạo thêm 4 đặc trưng tương tác hành vi mới và lọc bằng kiểm định **ANOVA F-score (`p < 0.05`)** trên tập `Train`:
- `EngagementScore = TimeSpentOnWebsite * NumberOfPurchases` (`F = 131.50`)
- `Loyalty_x_Discount = LoyaltyProgram * DiscountsAvailed` (`F = 126.75`)
- `Income_x_Time = (AnnualIncome / 10000) * TimeSpentOnWebsite` (`F = 111.87`)
- `IncomePerAge = AnnualIncome / Age` (`F = 83.35`)
- Giữ lại **10 đặc trưng mạnh** (`p < 0.05`) và loại bỏ **6 đặc trưng nhiễu** (`Gender`, `ProductCategory_0..4`).

<details>
<summary><b>Xem trước biểu đồ EDA (bấm để mở rộng)</b></summary>

| Phân bố nhãn `PurchaseStatus` | Ma trận tương quan (Heatmap) |
|:---:|:---:|
| ![Target Distribution](data_script/eda_outputs/01_target_distribution.png) | ![Correlation Heatmap](data_script/eda_outputs/07_correlation_heatmap.png) |

| Scatter & Boxplot theo nhãn | Tỷ lệ mua hàng theo nhóm |
|:---:|:---:|
| ![Scatter and Boxplot](data_script/eda_outputs/05_scatter_and_boxplot_by_target.png) | ![Purchase Rate](data_script/eda_outputs/06_purchase_rate_by_group.png) |

</details>

---

## 5. Cấu trúc thư mục

```text
Potential-Customer-Prediction/
├── raw/
│   └── customer_purchase_data.csv        # Dữ liệu gốc (1.500 dòng x 9 cột)
├── split/
│   ├── train.csv                         # 70% (1.050 mẫu)
│   ├── val.csv                           # 15% (225 mẫu)
│   └── test.csv                          # 15% (225 mẫu)
├── dataset/
│   ├── {train,val,test}_clean.csv        # Sau làm sạch, xóa trùng Train & IQR
│   ├── {train,val,test}_encoded.csv      # Sau One-Hot Encoding (12 cột, chưa scale)
│   ├── {train,val,test}_scaled.csv       # Sau StandardScaler (12 cột)
│   ├── {train,val,test}_pca.csv          # Sau PCA giữ >= 90% phương sai (10 chiều)
│   ├── {train,val,test}_fe.csv           # Sau Feature Engineering + ANOVA (10 cột, chưa scale)
│   └── {train,val,test}_fe_scaled.csv    # Sau Feature Engineering + StandardScaler (10 cột)
├── data_script/
│   ├── EDA_script.py                     # Khám phá dữ liệu & giao diện xem biểu đồ EDA
│   ├── eda_outputs/                      # 7 biểu đồ EDA xuất PNG
│   ├── split_script.py                   # Chia tập 70/15/15 (stratify)
│   ├── preprocess_script.py              # Xử lý thiếu, trùng & ngoại lệ IQR
│   ├── encode_script.py                  # One-Hot Encoding
│   ├── scale_script.py                   # StandardScaler
│   ├── pca_script.py                     # PCA tự cài & đối chiếu sklearn
│   └── feature_engineering_script.py     # Tạo đặc trưng mới & lọc ANOVA F-score
├── KNN/
│   ├── knn_manual.py                     # KNN tự cài (Euclidean/Manhattan)
│   ├── knn_sklearn.py                    # Đối chiếu KNeighborsClassifier của sklearn
│   └── knn_gui.py                        # Giao diện trực quan từng bước KNN
├── logistic-regression/
│   ├── logistic_regression_manual.py     # Logistic Regression Gradient Descent tự cài
│   ├── logistic_regression_sklearn.py    # Đối chiếu LogisticRegression của sklearn
│   └── logistic_regression_gui.py        # Giao diện trực quan từng bước Logistic
├── RandomForest/
│   ├── rf_manual.py                      # Random Forest tự cài (Bootstrap, Gini)
│   ├── rf_sklearn.py                     # Đối chiếu RandomForestClassifier của sklearn
│   └── rf_gui.py                         # Giao diện trực quan & vẽ cây quyết định
├── sample.csv                            # 8 mẫu cân bằng dùng cho bài tính tay
├── KNN_Log_RF_colab.ipynb                # Notebook Colab đối chiếu chi tiết từng phép tính
└── README.md
```

---

## 6. Kết quả thực nghiệm

### Tổng hợp so sánh 3 thuật toán (trên bộ Feature Engineering tốt nhất)

| Thuật toán | Đầu vào | Cấu hình tốt nhất (Val) | Val Acc (%) | Tự cài Test Acc (%) | Sklearn Test Acc (%) | F1-Score (%) | Độ khớp Tự cài vs Sklearn |
|---|---|---|---:|---:|---:|---:|---:|
| **Random Forest** | FE (chưa scale, 10 cột) | `K = 9 cây, m = 3, depth = 4` | 85.78% | **92.00%** | 91.56% | **90.53%** | 92.44% |
| **K-Nearest Neighbors** | FE + StandardScaler (10 cột) | `euclidean, K = 5` | 85.78% | **90.22%** | 90.22% | **88.54%** | **100.00%** |
| **Logistic Regression** | FE + StandardScaler (10 cột) | `lr = 0.1, best_epoch = 534` | 83.56% | **84.00%** | 84.00% | **81.05%** | 97.33% |

### Chi tiết theo từng bộ đặc trưng

<details>
<summary><b>Bảng chi tiết KNN / Logistic Regression / Random Forest trên các bộ dữ liệu</b></summary>

#### K-Nearest Neighbors (KNN)
| Bộ dữ liệu | Số chiều | Cấu hình tối ưu | Val Acc (%) | Tự cài Test Acc (%) | Sklearn Test Acc (%) | F1-Score (%) | Khớp (%) |
|---|---:|---|---:|---:|---:|---:|---:|
| Feature Engineering (StandardScaler) | 10 | `euclidean, K=5` | 85.78% | **90.22%** | 90.22% | 88.54% | 100.00% |
| Gốc (StandardScaler) | 12 | `manhattan, K=7` | 83.56% | 83.56% | 83.56% | 80.42% | 100.00% |
| PCA (92.87% phương sai) | 10 | `euclidean, K=7` | 80.44% | 80.89% | 80.89% | 77.49% | 100.00% |

#### Logistic Regression (`lr = 0.1`, `epochs = 1000`)
| Bộ dữ liệu | Số chiều | Best Epoch | Val Acc (%) | Tự cài Test Acc (%) | Sklearn Test Acc (%) | F1-Score (%) | Khớp (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Feature Engineering (StandardScaler) | 10 | 534 | 83.56% | **84.00%** | 84.00% | 81.05% | 97.33% |
| Gốc (StandardScaler) | 12 | 1000 | 83.11% | 84.00% | 84.00% | 80.85% | 100.00% |
| PCA (92.87% phương sai) | 10 | 256 | 73.78% | 76.00% | 76.00% | 73.00% | 100.00% |

#### Random Forest (`max_depth = 4`, chọn ngẫu nhiên `m` thuộc tính tại mỗi nút)
| Bộ dữ liệu | `m / n` | Best K (Tự cài / Sklearn) | Val Acc TC (%) | Tự cài Test Acc (%) | Sklearn Test Acc (%) | F1-Score TC (%) | Khớp (%) |
|---|---:|---|---:|---:|---:|---:|---:|
| Feature Engineering (chưa scale) | 3 / 10 | `9 / 7` | 85.78% | **92.00%** | 91.56% | 90.53% | 92.44% |
| Gốc One-Hot (chưa scale) | 3 / 12 | `9 / 9` | 83.56% | 88.00% | 90.22% | 86.01% | 92.44% |
| Gốc đã làm sạch (chưa scale) | 2 / 8 | `5 / 9` | 88.00% | 91.56% | 88.89% | 89.73% | 89.33% |

</details>

### Nhận xét nhanh
- **Random Forest** đạt hiệu năng cao nhất (**92.00% Test Acc, 90.53% F1**) nhờ khả năng nắm bắt quan hệ phi tuyến giữa tuổi, thu nhập, thời gian xem web và mã giảm giá mà không cần chuẩn hóa dữ liệu.
- **KNN** cải thiện mạnh nhất sau khi làm **Feature Engineering & lọc ANOVA** (Test Acc tăng từ `83.56% → 90.22%`) do loại bỏ được 6 chiều nhiễu (`Gender`, `ProductCategory_0..4`) làm lệch khoảng cách Euclidean, đồng thời khớp **100%** với `scikit-learn`.
- **Logistic Regression** đạt tốc độ nhanh, dễ diễn giải qua dấu của trọng số `w`, ổn định ở mức **84.00% Test Acc** (phản ánh giới hạn tự nhiên của ranh giới tuyến tính trên bài toán này).
- **PCA** làm giảm nhẹ độ chính xác trên cả KNN và Logistic Regression do nén tuyến tính 12 chiều về 10 chiều làm mờ một phần thông tin phân tách giữa các đặc trưng.

---

## 7. Cài đặt & Hướng dẫn chạy

### Yêu cầu môi trường
- Python `3.12+` (đã tích hợp sẵn `tkinter`)
- Cài đặt các thư viện cần thiết:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn
```

### Chạy lại toàn bộ pipeline dữ liệu (tùy chọn — dữ liệu đã có sẵn trong `split/` và `dataset/`)

```bash
python data_script/split_script.py
python data_script/preprocess_script.py
python data_script/encode_script.py
python data_script/scale_script.py
python data_script/pca_script.py
python data_script/feature_engineering_script.py
```

### Mở các giao diện tương tác (GUI)

```bash
# 1. Giao diện khám phá dữ liệu (EDA)
python data_script/EDA_script.py

# 2. Giao diện thuật toán KNN (Tự cài & Sklearn)
python KNN/knn_gui.py

# 3. Giao diện thuật toán Logistic Regression (Tự cài & Sklearn)
python logistic-regression/logistic_regression_gui.py

# 4. Giao diện thuật toán Random Forest (Tự cài & Sklearn)
python RandomForest/rf_gui.py
```

---

## 8. Đối chiếu tính tay trên Google Colab

Để kiểm chứng chi tiết từng phép tính (IQR, One-Hot, `mean/std`, bảng khoảng cách Euclidean/Manhattan, `z/sigmoid/dw/db` theo từng epoch, bảng `GiniGain` và đường đi từng cây), upload 2 file sau lên **Google Colab** rồi chọn **Run all**:
- [`KNN_Log_RF_colab.ipynb`](KNN_Log_RF_colab.ipynb)
- [`sample.csv`](sample.csv) *(tùy chọn — notebook đã tích hợp sẵn dữ liệu dự phòng nếu chưa upload file)*
