import math
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "raw" / "customer_purchase_data.csv"
OUT_DIR = Path(__file__).resolve().parent / "eda_outputs"

TARGET = "PurchaseStatus"
NUM_COLS = ["Age", "AnnualIncome", "NumberOfPurchases", "TimeSpentOnWebsite", "DiscountsAvailed"]
CAT_COLS = ["Gender", "ProductCategory", "LoyaltyProgram"]


# 1.2. Các hàm vẽ biểu đồ phân phối
def fig_target_distribution(df):
    counts = df[TARGET].value_counts().sort_index()
    pct = (counts / len(df) * 100).round(2)

    fig = Figure(figsize=(7.5, 4.8), dpi=100)
    ax = fig.add_subplot(111)
    bars = ax.bar(
        ["0 (Không mua)", "1 (Có mua)"],
        counts.values,
        color=["#4C72B0", "#55A868"],
        width=0.48,
    )
    for bar, k in zip(bars, counts.index):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + len(df) * 0.015,
            f"{counts[k]:,}\n({pct[k]:.2f}%)",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Phân bố nhãn PurchaseStatus", fontsize=13, fontweight="bold")
    ax.set_ylabel("Số lượng")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def fig_numeric_histograms(df):
    n_cols = 3
    n_rows = math.ceil(len(NUM_COLS) / n_cols)
    fig = Figure(figsize=(13, 4.2 * n_rows), dpi=100)

    for i, col in enumerate(NUM_COLS, 1):
        ax = fig.add_subplot(n_rows, n_cols, i)
        vals = df[col].dropna().to_numpy(dtype=float)
        ax.hist(vals, bins=25, density=True, color="royalblue", alpha=0.7, edgecolor="white")
        x_grid = np.linspace(vals.min(), vals.max(), 200)
        ax.plot(x_grid, gaussian_kde(vals)(x_grid), color="navy", linewidth=1.8)
        ax.set_title(f"Histogram of {col}", fontweight="bold")
        ax.set_ylabel("Density")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def fig_numeric_boxplots(df):
    n_cols = 3
    n_rows = math.ceil(len(NUM_COLS) / n_cols)
    fig = Figure(figsize=(13, 4.2 * n_rows), dpi=100)

    for i, col in enumerate(NUM_COLS, 1):
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        n_out = int(((df[col] < lower) | (df[col] > upper)).sum())

        ax = fig.add_subplot(n_rows, n_cols, i)
        ax.boxplot(df[col].dropna(), patch_artist=True, boxprops=dict(facecolor="lightcoral"))
        ax.set_title(f"Boxplot of {col} ({n_out} ngoại lệ)", fontweight="bold")
        ax.set_xticks([])
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


def fig_categorical_distributions(df):
    fig = Figure(figsize=(13, 4.8), dpi=100)
    colors = ["#66c2a5", "#fc8d62", "#8da0cb"]

    for i, (col, color) in enumerate(zip(CAT_COLS, colors), 1):
        ax = fig.add_subplot(1, 3, i)
        vc = df[col].value_counts().sort_index()
        bars = ax.bar(vc.index.astype(str), vc.values, color=color, width=0.55)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + len(df) * 0.01, f"{int(h)}", ha="center", fontsize=9)
        ax.set_title(col, fontweight="bold")
        ax.set_ylabel("Số lượng")
        ax.set_ylim(0, vc.max() * 1.15)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


# 1.3. Các hàm vẽ biểu đồ tương quan
def fig_scatter_and_boxplot(df):
    fig = Figure(figsize=(13, 8.5), dpi=100)

    ax0 = fig.add_subplot(2, 3, 1)
    for cls, color in [(0, "#4C72B0"), (1, "#DD8452")]:
        sub = df[df[TARGET] == cls]
        ax0.scatter(sub["Age"], sub["TimeSpentOnWebsite"], c=color, label=f"Purchase={cls}", alpha=0.5, s=18)
    ax0.set_title("Age vs TimeSpentOnWebsite", fontweight="bold")
    ax0.set_xlabel("Age")
    ax0.set_ylabel("TimeSpentOnWebsite")
    ax0.legend(fontsize=8)
    ax0.grid(alpha=0.25)

    for idx, col in enumerate(NUM_COLS, 2):
        ax = fig.add_subplot(2, 3, idx)
        g0 = df.loc[df[TARGET] == 0, col]
        g1 = df.loc[df[TARGET] == 1, col]
        bp = ax.boxplot([g0, g1], tick_labels=["0", "1"], patch_artist=True)
        for patch, color in zip(bp["boxes"], ["#4C72B0", "#55A868"]):
            patch.set_facecolor(color)
        ax.set_title(f"{col} theo PurchaseStatus", fontweight="bold")
        ax.set_xlabel("PurchaseStatus")
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


def fig_purchase_rate(df):
    group_cols = CAT_COLS + ["DiscountsAvailed"]
    fig = Figure(figsize=(13, 8), dpi=100)
    overall_rate = df[TARGET].mean() * 100

    for i, col in enumerate(group_cols, 1):
        ax = fig.add_subplot(2, 2, i)
        stats = df.groupby(col)[TARGET].agg(["count", "mean"]).sort_index()
        bars = ax.bar(stats.index.astype(str), stats["mean"] * 100, color="#4C72B0", width=0.55)
        ax.axhline(overall_rate, color="red", linestyle="--", label=f"TB ({overall_rate:.1f}%)")
        for bar, (_, row) in zip(bars, stats.iterrows()):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=8.5)
        ax.set_title(f"Tỷ lệ mua hàng theo {col}", fontweight="bold")
        ax.set_ylabel("Tỷ lệ mua hàng (%)")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


def fig_correlation_heatmap(df):
    corr = df.corr(numeric_only=True)
    cols = corr.columns.tolist()

    fig = Figure(figsize=(9, 7.2), dpi=100)
    ax = fig.add_subplot(111)
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(cols, fontsize=9)

    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.values[i, j]
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color="white" if abs(val) > 0.5 else "black",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Correlation Heatmap", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


CHART_SPECS = [
    ("target", "Phân bố nhãn PurchaseStatus", "Kiểm tra số lượng và tỷ lệ khách hàng mua hàng (0 / 1)", "01_target_distribution.png", fig_target_distribution),
    ("hist", "Histogram các cột số", "Vẽ histogram kèm đường KDE để quan sát phân phối các cột số", "02_numeric_histograms.png", fig_numeric_histograms),
    ("box", "Boxplot & Ngoại lệ (IQR)", "Vẽ boxplot để xem khoảng phân vị và các điểm ngoại lệ", "03_numeric_boxplots.png", fig_numeric_boxplots),
    ("cat", "Phân bố các cột phân loại", "Xem số lượng mẫu theo Gender, ProductCategory và LoyaltyProgram", "04_categorical_distributions.png", fig_categorical_distributions),
    ("scatter", "Scatter & Boxplot theo nhãn", "Quan sát các cột số phân tách 2 nhóm PurchaseStatus ra sao", "05_scatter_and_boxplot_by_target.png", fig_scatter_and_boxplot),
    ("rate", "Tỷ lệ mua hàng theo nhóm", "So sánh tỷ lệ mua hàng (%) theo các cột phân loại và DiscountsAvailed", "06_purchase_rate_by_group.png", fig_purchase_rate),
    ("heatmap", "Heatmap tương quan", "Ma trận tương quan giữa toàn bộ các biến và nhãn PurchaseStatus", "07_correlation_heatmap.png", fig_correlation_heatmap),
]


# Giao diện EDA
class EDAApp(tk.Tk):
    def __init__(self, df: pd.DataFrame):
        super().__init__()
        self.df = df
        self.title("EDA - Customer Purchase Prediction (customer_purchase_data.csv)")
        self.geometry("1260x760")
        self.minsize(1000, 620)
        self.configure(bg="#f1f5f9")

        self.buttons = {}
        self.active_key = None
        self.chart_cache = {}

        self._build_layout()
        self.show_data_table()

    def _build_layout(self):
        sidebar = tk.Frame(self, bg="#1e293b", width=260)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        tk.Label(
            sidebar,
            text="KHÁM PHÁ DỮ LIỆU\n(EDA)",
            bg="#1e293b",
            fg="white",
            font=("Segoe UI", 13, "bold"),
            justify="left",
        ).pack(anchor="w", padx=16, pady=(18, 4))

        tk.Label(
            sidebar,
            text=f"customer_purchase_data.csv\n{len(self.df):,} dòng × {self.df.shape[1]} cột",
            bg="#1e293b",
            fg="#94a3b8",
            font=("Segoe UI", 9),
            justify="left",
        ).pack(anchor="w", padx=16, pady=(0, 14))

        self._add_section(sidebar, "1.1. TẢI VÀ XEM DỮ LIỆU")
        self._add_nav_btn(sidebar, "table", "Xem bảng dữ liệu", self.show_data_table)
        self._add_nav_btn(sidebar, "stats", "Thông tin & Thống kê", self.show_summary)

        self._add_section(sidebar, "1.2. TRỰC QUAN HÓA PHÂN PHỐI")
        for key, label, desc, _, fn in CHART_SPECS[:4]:
            self._add_nav_btn(sidebar, key, label, lambda k=key, l=label, d=desc, f=fn: self.show_chart(k, l, d, f))

        self._add_section(sidebar, "1.3. PHÂN TÍCH TƯƠNG QUAN")
        for key, label, desc, _, fn in CHART_SPECS[4:]:
            self._add_nav_btn(sidebar, key, label, lambda k=key, l=label, d=desc, f=fn: self.show_chart(k, l, d, f))

        tk.Frame(sidebar, bg="#334155", height=1).pack(fill="x", padx=16, pady=14)
        tk.Button(
            sidebar,
            text="Lưu toàn bộ biểu đồ (PNG)",
            command=self.export_all_charts,
            bg="#0f766e",
            fg="white",
            activebackground="#115e59",
            activeforeground="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            pady=8,
        ).pack(fill="x", padx=16, pady=(0, 16))

        right = tk.Frame(self, bg="#f8fafc")
        right.pack(side="right", fill="both", expand=True)

        header = tk.Frame(right, bg="white", padx=20, pady=12)
        header.pack(fill="x")
        tk.Frame(right, bg="#e2e8f0", height=1).pack(fill="x")

        self.lbl_title = tk.Label(header, text="", bg="white", fg="#0f172a", font=("Segoe UI", 14, "bold"))
        self.lbl_title.pack(anchor="w")
        self.lbl_desc = tk.Label(header, text="", bg="white", fg="#475569", font=("Segoe UI", 9))
        self.lbl_desc.pack(anchor="w", pady=(2, 0))

        self.content = tk.Frame(right, bg="#f8fafc")
        self.content.pack(fill="both", expand=True, padx=14, pady=12)

    def _add_section(self, parent, title):
        tk.Label(
            parent,
            text=title,
            bg="#1e293b",
            fg="#94a3b8",
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=16, pady=(12, 4))

    def _add_nav_btn(self, parent, key, text, cmd):
        btn = tk.Button(
            parent,
            text=text,
            command=cmd,
            bg="#334155",
            fg="#f1f5f9",
            activebackground="#2563eb",
            activeforeground="white",
            relief="flat",
            anchor="w",
            padx=12,
            pady=7,
            font=("Segoe UI", 9),
            cursor="hand2",
        )
        btn.pack(fill="x", padx=14, pady=2)
        self.buttons[key] = btn

    def _set_active(self, key, title, desc):
        if self.active_key in self.buttons:
            self.buttons[self.active_key].configure(bg="#334155", font=("Segoe UI", 9))
        self.active_key = key
        if key in self.buttons:
            self.buttons[key].configure(bg="#2563eb", font=("Segoe UI", 9, "bold"))
        self.lbl_title.configure(text=title)
        self.lbl_desc.configure(text=desc)

        for w in self.content.winfo_children():
            w.destroy()

    def show_data_table(self):
        self._set_active("table", "Xem bảng dữ liệu (customer_purchase_data.csv)", "Xem trực tiếp các dòng dữ liệu và lọc nhanh theo nhãn PurchaseStatus")

        bar = tk.Frame(self.content, bg="#f8fafc")
        bar.pack(fill="x", pady=(0, 8))

        tk.Label(bar, text="Số dòng hiển thị:", bg="#f8fafc", font=("Segoe UI", 9)).pack(side="left")
        limit_var = tk.StringVar(value="100")
        ttk.Combobox(bar, textvariable=limit_var, values=["20", "100", "500", "Tất cả"], width=8, state="readonly").pack(side="left", padx=(6, 16))

        tk.Label(bar, text="Lọc PurchaseStatus:", bg="#f8fafc", font=("Segoe UI", 9)).pack(side="left")
        target_var = tk.StringVar(value="Tất cả")
        ttk.Combobox(bar, textvariable=target_var, values=["Tất cả", "0", "1"], width=8, state="readonly").pack(side="left", padx=(6, 16))

        count_lbl = tk.Label(bar, text="", bg="#f8fafc", fg="#475569", font=("Segoe UI", 9))
        count_lbl.pack(side="right")

        table_frame = tk.Frame(self.content, bg="white")
        table_frame.pack(fill="both", expand=True)

        cols = list(self.df.columns)
        tree = ttk.Treeview(table_frame, columns=cols, show="headings")
        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=tree.yview)
        hsb = ttk.Scrollbar(table_frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        for col in cols:
            tree.heading(col, text=col)
            tree.column(col, width=130, anchor="center")

        def load_rows(*_):
            tree.delete(*tree.get_children())
            sub = self.df
            if target_var.get() in ("0", "1"):
                sub = sub[sub[TARGET] == int(target_var.get())]
            lim = limit_var.get()
            view_df = sub if lim == "Tất cả" else sub.head(int(lim))
            for row in view_df.itertuples(index=False):
                vals = [f"{v:.2f}" if isinstance(v, float) else v for v in row]
                tree.insert("", "end", values=vals)
            count_lbl.configure(text=f"Đang hiển thị {len(view_df):,} / {len(sub):,} dòng")

        limit_var.trace_add("write", load_rows)
        target_var.trace_add("write", load_rows)
        load_rows()

    def show_summary(self):
        self._set_active("stats", "Thông tin & Thống kê mô tả", "Kiểm tra kiểu dữ liệu, giá trị thiếu, dòng trùng và thống kê mô tả")

        text_box = tk.Text(self.content, font=("Consolas", 10), bg="white", fg="#0f172a", relief="flat", padx=14, pady=12)
        vsb = ttk.Scrollbar(self.content, orient="vertical", command=text_box.yview)
        hsb = ttk.Scrollbar(self.content, orient="horizontal", command=text_box.xview)
        text_box.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set, wrap="none")

        text_box.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        self.content.rowconfigure(0, weight=1)
        self.content.columnconfigure(0, weight=1)

        info_rows = []
        for col in self.df.columns:
            null_cnt = int(self.df[col].isna().sum())
            info_rows.append({
                "Cột": col,
                "Kiểu": str(self.df[col].dtype),
                "Duy nhất": int(self.df[col].nunique(dropna=True)),
                "Thiếu (NaN)": null_cnt,
                "Min": round(float(self.df[col].min()), 2),
                "Max": round(float(self.df[col].max()), 2),
            })

        iqr_rows = []
        for col in NUM_COLS:
            Q1, Q3 = self.df[col].quantile(0.25), self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
            n_out = int(((self.df[col] < lower) | (self.df[col] > upper)).sum())
            iqr_rows.append({
                "Feature": col,
                "Q1": round(Q1, 2),
                "Median": round(self.df[col].median(), 2),
                "Q3": round(Q3, 2),
                "Ngưỡng dưới": round(lower, 2),
                "Ngưỡng trên": round(upper, 2),
                "Ngoại lệ": n_out,
            })

        corr = self.df.corr(numeric_only=True).round(3)

        lines = [
            f"Kích thước dữ liệu: {self.df.shape[0]:,} dòng x {self.df.shape[1]} cột",
            f"Số dòng trùng hoàn toàn: {int(self.df.duplicated().sum()):,}",
            "",
            "--- THÔNG TIN CÁC CỘT & GIÁ TRỊ THIẾU ---",
            pd.DataFrame(info_rows).to_string(index=False),
            "",
            "--- THỐNG KÊ MÔ TẢ (describe) ---",
            self.df.describe().round(2).to_string(),
            "",
            "--- NGOẠI LỆ THEO IQR ---",
            pd.DataFrame(iqr_rows).to_string(index=False),
            "",
            "--- MA TRẬN TƯƠNG QUAN ---",
            corr.to_string(),
        ]
        text_box.insert("1.0", "\n".join(lines))
        text_box.configure(state="disabled")

    def show_chart(self, key, title, desc, fig_fn):
        self._set_active(key, title, desc)

        if key not in self.chart_cache:
            self.chart_cache[key] = fig_fn(self.df)
        fig = self.chart_cache[key]

        card = tk.Frame(self.content, bg="white")
        card.pack(fill="both", expand=True)

        canvas = FigureCanvasTkAgg(fig, master=card)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, card, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    def export_all_charts(self):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        for key, _, _, fname, fn in CHART_SPECS:
            if key not in self.chart_cache:
                self.chart_cache[key] = fn(self.df)
            self.chart_cache[key].savefig(OUT_DIR / fname, dpi=150, bbox_inches="tight")
        messagebox.showinfo("Hoàn tất", f"Đã lưu 7 biểu đồ tại:\n{OUT_DIR}")


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    app = EDAApp(df)
    app.mainloop()
