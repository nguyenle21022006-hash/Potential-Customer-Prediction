from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensemble_core as ec

matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

MODEL_ORDER = ["knn", "lr", "rf", "voting", "wsoft"]
MODEL_LABELS_2L = ["KNN", "Logistic\nRegression", "Random\nForest", "Hard\nVoting", "Weighted\nSoft"]
MODEL_COLORS = {
    "knn": "#2563eb",
    "lr": "#f59e0b",
    "rf": "#10b981",
    "voting": "#7c3aed",
    "wsoft": "#ec4899",
}


class MainEnsembleApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Dự đoán khách hàng tiềm năng - Hệ thống tổng hợp (Voting)")
        self.geometry("1280x810")
        self.minsize(1100, 700)
        self.configure(bg="#f8fafc")

        self.preset_map = {cfg["label"]: key for key, cfg in ec.DATASET_PRESETS.items()}
        self.preset_var = tk.StringVar(value=ec.DATASET_PRESETS["fe"]["label"])

        self.current_mode = None
        self.bundle = None
        self.vote_filter = "all"
        self.compare_subview = "metrics"
        self.report_model = "voting"
        self.filtered_rows = []

        # trạng thái cho Tab 4 (Dự đoán khách hàng mới)
        self.input_vars = {}
        self.last_pred_res = None
        self.pinned_pred_res = None
        self.batch_df = None

        self.mode_btns = {}
        self.filter_btns = {}
        self.cmp_view_btns = {}
        self.report_btns = {}
        self.kpi_labels = {}

        self._configure_styles()
        self._build_ui()
        self._show_welcome()

    def _configure_styles(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("TNotebook", background="#f8fafc", borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background="#e2e8f0",
            foreground="#334155",
            padding=(16, 9),
            font=("Segoe UI", 10, "bold"),
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "white"), ("active", "#cbd5e1")],
            foreground=[("selected", "#1d4ed8")],
        )

        style.configure(
            "Main.Treeview",
            background="white",
            foreground="#0f172a",
            fieldbackground="white",
            rowheight=26,
            font=("Segoe UI", 9),
            borderwidth=0,
        )
        style.configure(
            "Main.Treeview.Heading",
            background="#f1f5f9",
            foreground="#1e293b",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padding=(6, 6),
        )
        style.map(
            "Main.Treeview",
            background=[("selected", "#dbeafe")],
            foreground=[("selected", "#0f172a")],
        )

        style.configure(
            "Cmp.Treeview",
            background="white",
            foreground="#0f172a",
            fieldbackground="white",
            rowheight=28,
            font=("Segoe UI", 9),
            borderwidth=0,
        )
        style.configure(
            "Cmp.Treeview.Heading",
            background="#f1f5f9",
            foreground="#0f172a",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padding=(6, 6),
        )
        style.map(
            "Cmp.Treeview",
            background=[("selected", "#dbeafe")],
            foreground=[("selected", "#0f172a")],
        )

        style.configure(
            "Pin.Treeview",
            background="white",
            foreground="#0f172a",
            fieldbackground="white",
            rowheight=20,
            font=("Segoe UI", 8),
            borderwidth=0,
        )
        style.configure(
            "Pin.Treeview.Heading",
            background="#f1f5f9",
            foreground="#0f172a",
            font=("Segoe UI", 8, "bold"),
            relief="flat",
            padding=(4, 3),
        )

    def _build_ui(self):
        # Thanh tiêu đề và chọn chế độ chạy
        top = tk.Frame(self, bg="white", padx=18, pady=12)
        top.pack(fill="x")
        tk.Frame(self, bg="#e2e8f0", height=1).pack(fill="x")

        title_wrap = tk.Frame(top, bg="white")
        title_wrap.pack(side="left", padx=(0, 14))
        tk.Label(
            title_wrap,
            text="Hệ thống tổng hợp (Voting)",
            bg="white",
            fg="#0f172a",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_wrap,
            text="Bỏ phiếu đa số từ KNN, Logistic Regression & Random Forest",
            bg="white",
            fg="#64748b",
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        ctrl = tk.Frame(top, bg="white")
        ctrl.pack(side="right")

        tk.Label(ctrl, text="Dữ liệu:", bg="white", fg="#475569", font=("Segoe UI", 9)).pack(side="left")
        combo = ttk.Combobox(
            ctrl,
            textvariable=self.preset_var,
            values=list(self.preset_map.keys()),
            state="readonly",
            width=30,
            font=("Segoe UI", 9),
        )
        combo.pack(side="left", padx=(6, 12))
        combo.bind("<<ComboboxSelected>>", self._on_preset_changed)

        for mode_key, text in [
            ("manual", "Tự cài (From Scratch)"),
            ("sklearn", "Thư viện (Sklearn)"),
        ]:
            btn = tk.Button(
                ctrl,
                text=text,
                command=lambda m=mode_key: self.run_mode(m),
                bg="#e2e8f0",
                fg="#0f172a",
                activebackground="#2563eb",
                activeforeground="white",
                relief="flat",
                padx=13,
                pady=7,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
            )
            btn.pack(side="left", padx=4)
            self.mode_btns[mode_key] = btn

        # Thanh mở giao diện con + trạng thái
        subbar = tk.Frame(self, bg="#f1f5f9", padx=18, pady=8)
        subbar.pack(fill="x")
        tk.Frame(self, bg="#e2e8f0", height=1).pack(fill="x")

        tk.Label(
            subbar,
            text="Giao diện con:",
            bg="#f1f5f9",
            fg="#475569",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 8))

        for _, (label, path) in ec.CHILD_APPS.items():
            tk.Button(
                subbar,
                text=label,
                command=lambda p=path, l=label: self._launch_child(p, l),
                bg="white",
                fg="#1e293b",
                activebackground="#eff6ff",
                activeforeground="#1d4ed8",
                relief="solid",
                bd=1,
                padx=11,
                pady=4,
                font=("Segoe UI", 9),
                cursor="hand2",
            ).pack(side="left", padx=3)

        self.btn_retrain = tk.Button(
            subbar,
            text="↻ Huấn luyện lại",
            command=self._retrain_current,
            bg="#e2e8f0",
            fg="#475569",
            disabledforeground="#94a3b8",
            relief="flat",
            padx=10,
            pady=4,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            state="disabled",
        )
        self.btn_retrain.pack(side="left", padx=(10, 0))

        self.status_lbl = tk.Label(
            subbar,
            text="Chưa chạy mô hình — chọn Tự cài hoặc Thư viện ở thanh trên",
            bg="#f1f5f9",
            fg="#475569",
            font=("Segoe UI", 9),
        )
        self.status_lbl.pack(side="right")

        # Vùng nội dung chính
        self.main_wrap = tk.Frame(self, bg="#f8fafc", padx=14, pady=12)
        self.main_wrap.pack(fill="both", expand=True)

        self.notebook = ttk.Notebook(self.main_wrap)
        self.tab_voting = tk.Frame(self.notebook, bg="#f8fafc")
        self.tab_compare = tk.Frame(self.notebook, bg="#f8fafc")
        self.tab_predict = tk.Frame(self.notebook, bg="#f8fafc")
        self.tab_report = tk.Frame(self.notebook, bg="#f8fafc")

        self.notebook.add(self.tab_voting, text="  1. Tổng hợp bỏ phiếu  ")
        self.notebook.add(self.tab_compare, text="  2. So sánh mô hình  ")
        self.notebook.add(self.tab_predict, text="  3. Dự đoán khách hàng mới  ")
        self.notebook.add(self.tab_report, text="  4. Báo cáo chi tiết  ")

        self._build_tab_voting()
        self._build_tab_compare()
        self._build_tab_predict()
        self._build_tab_report()

    # ---------------- TAB 1: VOTING ----------------
    def _build_tab_voting(self):
        kpi_row = tk.Frame(self.tab_voting, bg="#f8fafc")
        kpi_row.pack(fill="x", pady=(10, 10))
        for col in range(4):
            kpi_row.columnconfigure(col, weight=1, uniform="kpi")

        kpi_specs = [
            ("test_acc", "Test Accuracy (Hard Voting)", "#2563eb"),
            ("f1", "F1-Score (Có mua)", "#10b981"),
            ("val_acc", "Validation Accuracy", "#6366f1"),
            ("consensus", "Đồng thuận 3/3 mô hình", "#f59e0b"),
        ]
        for col, (key, title, accent) in enumerate(kpi_specs):
            card = tk.Frame(
                kpi_row,
                bg="white",
                highlightbackground="#e2e8f0",
                highlightthickness=1,
            )
            card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 6, 0 if col == 3 else 6))
            tk.Frame(card, bg=accent, height=4).pack(fill="x")
            inner = tk.Frame(card, bg="white", padx=14, pady=10)
            inner.pack(fill="both", expand=True)
            tk.Label(inner, text=title, bg="white", fg="#64748b", font=("Segoe UI", 9, "bold")).pack(anchor="w")
            val_lbl = tk.Label(inner, text="--", bg="white", fg="#0f172a", font=("Segoe UI", 20, "bold"))
            val_lbl.pack(anchor="w", pady=(2, 2))
            sub_lbl = tk.Label(inner, text="", bg="white", fg="#475569", font=("Segoe UI", 9))
            sub_lbl.pack(anchor="w")
            self.kpi_labels[key] = (val_lbl, sub_lbl)

        body = tk.Frame(self.tab_voting, bg="#f8fafc")
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=46, uniform="vbody")
        body.columnconfigure(1, weight=54, uniform="vbody")
        body.rowconfigure(0, weight=1)

        left_card = tk.Frame(body, bg="white", highlightbackground="#e2e8f0", highlightthickness=1, padx=8, pady=8)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.voting_chart_box = tk.Frame(left_card, bg="white")
        self.voting_chart_box.pack(fill="both", expand=True)

        right_card = tk.Frame(body, bg="white", highlightbackground="#e2e8f0", highlightthickness=1, padx=12, pady=10)
        right_card.grid(row=0, column=1, sticky="nsew")

        hdr = tk.Frame(right_card, bg="white")
        hdr.pack(fill="x", pady=(0, 8))
        tk.Label(
            hdr,
            text="Chi tiết phiếu bầu tập Test",
            bg="white",
            fg="#0f172a",
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left")

        fbar = tk.Frame(hdr, bg="white")
        fbar.pack(side="right")
        for fkey, flabel in [
            ("all", "Tất cả"),
            ("split", "Bất đồng 2-1"),
            ("ok", "Đúng"),
            ("err", "Sai"),
        ]:
            b = tk.Button(
                fbar,
                text=flabel,
                command=lambda k=fkey: self._set_vote_filter(k),
                bg="#f1f5f9",
                fg="#334155",
                relief="flat",
                padx=9,
                pady=3,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
            )
            b.pack(side="left", padx=2)
            self.filter_btns[fkey] = b

        tree_wrap = tk.Frame(right_card, bg="white")
        tree_wrap.pack(fill="both", expand=True)

        cols = ("idx", "knn", "lr", "rf", "votes", "ens", "actual", "kq")
        self.vote_tree = ttk.Treeview(tree_wrap, columns=cols, show="headings", style="Main.Treeview")
        headers = [
            ("idx", "Mẫu #", 58),
            ("knn", "KNN", 72),
            ("lr", "Logistic", 72),
            ("rf", "RF", 72),
            ("votes", "Phiếu 0:1", 74),
            ("ens", "Voting", 74),
            ("actual", "Thực tế", 74),
            ("kq", "Kết quả", 68),
        ]
        for cid, text, w in headers:
            self.vote_tree.heading(cid, text=text)
            self.vote_tree.column(cid, width=w, anchor="center", stretch=True)

        self.vote_tree.tag_configure("ok", background="#ffffff")
        self.vote_tree.tag_configure("split_ok", background="#fefce8")
        self.vote_tree.tag_configure("err", background="#fef2f2", foreground="#b91c1c")

        sb = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.vote_tree.yview)
        self.vote_tree.configure(yscrollcommand=sb.set)
        self.vote_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.vote_tree.bind("<<TreeviewSelect>>", self._on_vote_row_select)

        detail = tk.Frame(right_card, bg="#f8fafc", highlightbackground="#e2e8f0", highlightthickness=1, padx=10, pady=8)
        detail.pack(fill="x", pady=(8, 0))
        self.detail_probs_lbl = tk.Label(
            detail,
            text="Chọn một dòng trong bảng để xem xác suất của 3 mô hình và thông tin khách hàng.",
            bg="#f8fafc",
            fg="#0f172a",
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.detail_probs_lbl.pack(fill="x")
        self.detail_raw_lbl = tk.Label(
            detail,
            text="",
            bg="#f8fafc",
            fg="#475569",
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.detail_raw_lbl.pack(fill="x", pady=(2, 0))

    # ---------------- TAB 2: SO SÁNH MÔ HÌNH ----------------
    def _build_tab_compare(self):
        tbl_card = tk.Frame(
            self.tab_compare,
            bg="white",
            highlightbackground="#e2e8f0",
            highlightthickness=1,
            padx=14,
            pady=9,
        )
        tbl_card.pack(fill="x", pady=(10, 10))

        hdr = tk.Frame(tbl_card, bg="white")
        hdr.pack(fill="x", pady=(0, 6))
        self.cmp_title_lbl = tk.Label(
            hdr,
            text="So sánh 3 mô hình đơn lẻ, Hard Voting và Weighted Soft Voting",
            bg="white",
            fg="#0f172a",
            font=("Segoe UI", 11, "bold"),
        )
        self.cmp_title_lbl.pack(side="left")

        vbar = tk.Frame(hdr, bg="white")
        vbar.pack(side="right")
        for vkey, vlabel in [
            ("metrics", "Biểu đồ chỉ số"),
            ("cm", "5 Ma trận nhầm lẫn"),
            ("man_vs_sk", "Tự cài vs Thư viện"),
        ]:
            b = tk.Button(
                vbar,
                text=vlabel,
                command=lambda k=vkey: self._set_compare_subview(k),
                bg="#f1f5f9",
                fg="#334155",
                relief="flat",
                padx=12,
                pady=5,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
            )
            b.pack(side="left", padx=3)
            self.cmp_view_btns[vkey] = b

        cols = ("model", "config", "train", "val", "test", "prec", "rec", "f1", "ms", "match")
        self.cmp_tree = ttk.Treeview(tbl_card, columns=cols, show="headings", height=5, style="Cmp.Treeview")
        col_specs = [
            ("model", "Mô hình", 155, "w"),
            ("config", "Cấu hình tối ưu (chọn trên Val)", 240, "w"),
            ("train", "Train (%)", 78, "center"),
            ("val", "Val (%)", 78, "center"),
            ("test", "Test (%)", 82, "center"),
            ("prec", "Precision (%)", 92, "center"),
            ("rec", "Recall (%)", 82, "center"),
            ("f1", "F1-Score (%)", 92, "center"),
            ("ms", "Test (ms)", 78, "center"),
            ("match", "Khớp SK (%)", 88, "center"),
        ]
        for cid, text, w, anchor in col_specs:
            self.cmp_tree.heading(cid, text=text)
            self.cmp_tree.column(cid, width=w, anchor=anchor, stretch=True)

        self.cmp_tree.tag_configure("normal", background="#ffffff")
        self.cmp_tree.tag_configure("voting", background="#eff6ff", foreground="#1e3a8a")
        self.cmp_tree.tag_configure("wsoft", background="#fdf2f8", foreground="#9d174d")
        self.cmp_tree.pack(fill="x")

        chart_card = tk.Frame(
            self.tab_compare,
            bg="white",
            highlightbackground="#e2e8f0",
            highlightthickness=1,
            padx=10,
            pady=8,
        )
        chart_card.pack(fill="both", expand=True)
        self.compare_chart_box = tk.Frame(chart_card, bg="white")
        self.compare_chart_box.pack(fill="both", expand=True)

    # ---------------- TAB 3: DỰ ĐOÁN KHÁCH HÀNG MỚI ----------------
    def _build_tab_predict(self):
        body = tk.Frame(self.tab_predict, bg="#f8fafc")
        body.pack(fill="both", expand=True, pady=(10, 0))
        body.columnconfigure(0, weight=42, uniform="pbody")
        body.columnconfigure(1, weight=58, uniform="pbody")
        body.rowconfigure(0, weight=1)

        # Cột trái: form nhập thông tin + demo nhanh + dự đoán CSV
        left_card = tk.Frame(
            body, bg="white", highlightbackground="#e2e8f0", highlightthickness=1, padx=14, pady=9
        )
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        tk.Label(
            left_card,
            text="Nhập thông tin khách hàng mới",
            bg="white",
            fg="#0f172a",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left_card,
            text="Có thể để trống bất kỳ ô nào — tự điền median/mode của tập Train.",
            bg="white",
            fg="#64748b",
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(1, 6))

        # Nút demo nhanh
        demo_row = tk.Frame(left_card, bg="white")
        demo_row.pack(fill="x", pady=(0, 6))
        for txt, cmd in [
            ("Mẫu có mua", self._fill_sample_buyer),
            ("Mẫu không mua", self._fill_sample_nonbuyer),
            ("Bỏ trống 3 ô", self._drop_three_key_fields),
            ("Xóa trắng", self._clear_predict_form),
        ]:
            tk.Button(
                demo_row,
                text=txt,
                command=cmd,
                bg="#f1f5f9",
                fg="#1e293b",
                activebackground="#dbeafe",
                relief="flat",
                padx=8,
                pady=3,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
            ).pack(side="left", padx=(0, 5))

        form = tk.Frame(left_card, bg="white")
        form.pack(fill="x")
        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)

        field_specs = [
            ("Age", "Tuổi (18–70)", "entry", "VD: 32"),
            ("Gender", "Giới tính", "combo", ["(Bỏ trống)", "0 - Nam", "1 - Nữ"]),
            ("AnnualIncome", "Thu nhập năm ($)", "entry", "VD: 115000"),
            ("NumberOfPurchases", "Số lần mua trước (0–20)", "entry", "VD: 14"),
            (
                "ProductCategory",
                "Danh mục sản phẩm",
                "combo",
                ["(Bỏ trống)", "0 - Điện tử", "1 - Thời trang", "2 - Gia dụng", "3 - Sắc đẹp", "4 - Thể thao"],
            ),
            ("TimeSpentOnWebsite", "Thời gian trên web (phút)", "entry", "VD: 42.5"),
            ("LoyaltyProgram", "Thành viên Loyalty", "combo", ["(Bỏ trống)", "0 - Không", "1 - Có"]),
            ("DiscountsAvailed", "Số mã giảm giá (0–5)", "entry", "VD: 4"),
        ]

        for idx, (col, label, kind, meta) in enumerate(field_specs):
            row_i = idx // 2
            col_i = idx % 2
            cell = tk.Frame(form, bg="white", padx=4, pady=3)
            cell.grid(row=row_i, column=col_i, sticky="ew")

            tag_star = " *" if col in ec.KEY_FEATURES else ""
            tk.Label(
                cell,
                text=label + tag_star,
                bg="white",
                fg="#334155",
                font=("Segoe UI", 8, "bold"),
            ).pack(anchor="w")

            var = tk.StringVar(value="(Bỏ trống)" if kind == "combo" else "")
            self.input_vars[col] = (var, kind)
            if kind == "entry":
                ent = tk.Entry(
                    cell,
                    textvariable=var,
                    bg="#f8fafc",
                    fg="#0f172a",
                    relief="solid",
                    bd=1,
                    font=("Segoe UI", 9),
                )
                ent.pack(fill="x", ipady=2, pady=(1, 0))
            else:
                cb = ttk.Combobox(
                    cell,
                    textvariable=var,
                    values=meta,
                    state="readonly",
                    font=("Segoe UI", 9),
                )
                cb.pack(fill="x", pady=(1, 0))

        tk.Label(
            left_card,
            text="* Biến có ý nghĩa thống kê cao (ANOVA p < 0.05)",
            bg="white",
            fg="#64748b",
            font=("Segoe UI", 8),
        ).pack(anchor="w", padx=4, pady=(2, 6))

        # Nút dự đoán và ghim so sánh
        act_row = tk.Frame(left_card, bg="white")
        act_row.pack(fill="x", pady=(0, 8))
        tk.Button(
            act_row,
            text="▶ Dự đoán ngay",
            command=self._run_single_predict,
            bg="#2563eb",
            fg="white",
            activebackground="#1d4ed8",
            activeforeground="white",
            relief="flat",
            padx=14,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="left", fill="x", expand=True, padx=(0, 6))

        tk.Button(
            act_row,
            text="Ghim mốc so sánh",
            command=self._pin_current_prediction,
            bg="#0f766e",
            fg="white",
            activebackground="#115e59",
            activeforeground="white",
            relief="flat",
            padx=12,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="left")

        # Khung dự đoán hàng loạt CSV
        tk.Frame(left_card, bg="#e2e8f0", height=1).pack(fill="x", pady=(2, 7))
        tk.Label(
            left_card,
            text="Dự đoán hàng loạt từ file CSV",
            bg="white",
            fg="#0f172a",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left_card,
            text="Hỗ trợ file có ô trống (VD: sample.csv) và xuất kết quả CSV.",
            bg="white",
            fg="#64748b",
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(1, 5))

        csv_row = tk.Frame(left_card, bg="white")
        csv_row.pack(fill="x")
        tk.Button(
            csv_row,
            text="Chọn file CSV & Dự đoán",
            command=self._run_batch_csv,
            bg="white",
            fg="#1e293b",
            relief="solid",
            bd=1,
            padx=10,
            pady=4,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        ).pack(side="left", padx=(0, 6))

        self.btn_export_csv = tk.Button(
            csv_row,
            text="Xuất file kết quả CSV",
            command=self._export_batch_csv,
            bg="#e2e8f0",
            fg="#475569",
            disabledforeground="#94a3b8",
            relief="flat",
            padx=10,
            pady=4,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            state="disabled",
        )
        self.btn_export_csv.pack(side="left")

        self.csv_status_lbl = tk.Label(
            left_card,
            text="",
            bg="white",
            fg="#0f766e",
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.csv_status_lbl.pack(fill="x", pady=(4, 0))

        # Cột phải: Kết quả + Giải thích 3 mô hình + So sánh Thiếu vs Đủ
        right_wrap = tk.Frame(body, bg="#f8fafc")
        right_wrap.grid(row=0, column=1, sticky="nsew")

        # Card 1: Banner kết quả chính + gợi ý Marketing
        self.pred_banner = tk.Frame(
            right_wrap, bg="white", highlightbackground="#e2e8f0", highlightthickness=1, padx=14, pady=9
        )
        self.pred_banner.pack(fill="x", pady=(0, 8))

        btop = tk.Frame(self.pred_banner, bg="white")
        btop.pack(fill="x")
        self.pred_verdict_lbl = tk.Label(
            btop,
            text="Chưa có dự đoán — nhập thông tin (hoặc chọn mẫu) rồi nhấn 'Dự đoán ngay'",
            bg="white",
            fg="#475569",
            font=("Segoe UI", 11, "bold"),
        )
        self.pred_verdict_lbl.pack(side="left")

        self.pred_conf_badge = tk.Label(
            btop,
            text="",
            bg="white",
            fg="#0f172a",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
        )
        self.pred_conf_badge.pack(side="right")

        self.pred_sub_lbl = tk.Label(
            self.pred_banner,
            text="",
            bg="white",
            fg="#334155",
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.pred_sub_lbl.pack(fill="x", pady=(4, 1))

        self.pred_advice_lbl = tk.Label(
            self.pred_banner,
            text="",
            bg="white",
            fg="#0f766e",
            font=("Segoe UI", 8, "bold"),
            anchor="w",
            wraplength=680,
            justify="left",
        )
        self.pred_advice_lbl.pack(fill="x")

        # Card 2: Phiếu bầu & Giải thích từng mô hình
        exp_card = tk.Frame(
            right_wrap, bg="white", highlightbackground="#e2e8f0", highlightthickness=1, padx=12, pady=8
        )
        exp_card.pack(fill="x", pady=(0, 8))
        tk.Label(
            exp_card,
            text="Chi tiết phiếu bầu & giải thích từ 3 mô hình",
            bg="white",
            fg="#0f172a",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        self.exp_rows = {}
        for key, name, color in [
            ("knn", "KNN", "#2563eb"),
            ("lr", "Logistic Regression", "#f59e0b"),
            ("rf", "Random Forest", "#10b981"),
        ]:
            row = tk.Frame(exp_card, bg="#f8fafc", highlightbackground="#e2e8f0", highlightthickness=1, padx=9, pady=4)
            row.pack(fill="x", pady=2)
            top_r = tk.Frame(row, bg="#f8fafc")
            top_r.pack(fill="x")
            tk.Label(top_r, text=name, bg="#f8fafc", fg=color, font=("Segoe UI", 9, "bold")).pack(side="left")
            vote_lbl = tk.Label(top_r, text="--", bg="#f8fafc", fg="#0f172a", font=("Segoe UI", 9, "bold"))
            vote_lbl.pack(side="right")
            exp_lbl = tk.Label(
                row,
                text="",
                bg="#f8fafc",
                fg="#475569",
                font=("Segoe UI", 8),
                anchor="w",
                wraplength=670,
                justify="left",
            )
            exp_lbl.pack(fill="x", pady=(1, 0))
            self.exp_rows[key] = (vote_lbl, exp_lbl)

        self.wsoft_ref_lbl = tk.Label(
            exp_card,
            text="",
            bg="white",
            fg="#64748b",
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.wsoft_ref_lbl.pack(fill="x", pady=(4, 0))

        # Card 3: Chia 2 cột dưới — Trái: Xử lý ô thiếu | Phải: So sánh mốc (Thiếu vs Đủ / What-If)
        bottom_split = tk.Frame(right_wrap, bg="#f8fafc")
        bottom_split.pack(fill="both", expand=True)
        bottom_split.columnconfigure(0, weight=46, uniform="pb")
        bottom_split.columnconfigure(1, weight=54, uniform="pb")
        bottom_split.rowconfigure(0, weight=1)

        miss_card = tk.Frame(
            bottom_split, bg="white", highlightbackground="#e2e8f0", highlightthickness=1, padx=10, pady=8
        )
        miss_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        tk.Label(
            miss_card,
            text="Xử lý dữ liệu thiếu (Train Imputation)",
            bg="white",
            fg="#0f172a",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 4))
        miss_wrap = tk.Frame(miss_card, bg="#f8fafc")
        miss_wrap.pack(fill="both", expand=True)
        self.miss_text = tk.Text(
            miss_wrap,
            bg="#f8fafc",
            fg="#334155",
            font=("Segoe UI", 8),
            relief="flat",
            wrap="word",
            padx=6,
            pady=4,
        )
        miss_sb = ttk.Scrollbar(miss_wrap, orient="vertical", command=self.miss_text.yview)
        self.miss_text.configure(yscrollcommand=miss_sb.set)
        self.miss_text.pack(side="left", fill="both", expand=True)
        miss_sb.pack(side="right", fill="y")
        self.miss_text.configure(state="disabled")

        pin_card = tk.Frame(
            bottom_split, bg="white", highlightbackground="#e2e8f0", highlightthickness=1, padx=10, pady=8
        )
        pin_card.grid(row=0, column=1, sticky="nsew")
        tk.Label(
            pin_card,
            text="So sánh Mốc đã ghim vs Hiện tại (Thiếu/Đủ)",
            bg="white",
            fg="#0f172a",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        pcols = ("metric", "pin", "now", "diff")
        self.pin_tree = ttk.Treeview(pin_card, columns=pcols, show="headings", height=6, style="Pin.Treeview")
        for cid, txt, w, anc in [
            ("metric", "Chỉ số", 104, "w"),
            ("pin", "Mốc ghim", 72, "center"),
            ("now", "Hiện tại", 72, "center"),
            ("diff", "Chênh lệch", 76, "center"),
        ]:
            self.pin_tree.heading(cid, text=txt)
            self.pin_tree.column(cid, width=w, anchor=anc, stretch=True)
        self.pin_tree.tag_configure("hi", background="#eff6ff", foreground="#1e3a8a")
        self.pin_tree.pack(fill="both", expand=True)

        self.pin_note_lbl = tk.Label(
            pin_card,
            text="Nhấn 'Ghim mốc so sánh' rồi bổ sung ô thiếu và bấm 'Dự đoán ngay'.",
            bg="white",
            fg="#64748b",
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.pin_note_lbl.pack(fill="x", pady=(4, 0))

    # ---------------- TAB 4: BÁO CÁO CHI TIẾT ----------------
    def _build_tab_report(self):
        top = tk.Frame(self.tab_report, bg="#f8fafc")
        top.pack(fill="x", pady=(10, 8))

        tk.Label(
            top,
            text="Chọn mô hình xem báo cáo:",
            bg="#f8fafc",
            fg="#334155",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 8))

        for mkey, mlabel in [
            ("voting", "Hard Voting"),
            ("wsoft", "Weighted Soft"),
            ("knn", "KNN"),
            ("lr", "Logistic Regression"),
            ("rf", "Random Forest"),
        ]:
            b = tk.Button(
                top,
                text=mlabel,
                command=lambda k=mkey: self._select_report_model(k),
                bg="#e2e8f0",
                fg="#0f172a",
                relief="flat",
                padx=12,
                pady=5,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
            )
            b.pack(side="left", padx=3)
            self.report_btns[mkey] = b

        card = tk.Frame(
            self.tab_report,
            bg="white",
            highlightbackground="#e2e8f0",
            highlightthickness=1,
            padx=16,
            pady=14,
        )
        card.pack(fill="both", expand=True)

        self.report_text = tk.Text(
            card,
            bg="white",
            fg="#0f172a",
            font=("Consolas", 10),
            relief="flat",
            wrap="word",
            padx=8,
            pady=6,
        )
        sb = ttk.Scrollbar(card, orient="vertical", command=self.report_text.yview)
        self.report_text.configure(yscrollcommand=sb.set)
        self.report_text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def _set_text_box(self, widget: tk.Text, content: str):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", content)
        widget.configure(state="disabled")

    def _show_welcome(self):
        self.notebook.pack_forget()
        self.welcome_frame = tk.Frame(self.main_wrap, bg="#f8fafc")
        self.welcome_frame.pack(fill="both", expand=True)

        card = tk.Frame(
            self.welcome_frame,
            bg="white",
            highlightbackground="#e2e8f0",
            highlightthickness=1,
            padx=36,
            pady=30,
        )
        card.place(relx=0.5, rely=0.46, anchor="center")

        tk.Label(
            card,
            text="Hệ thống dự đoán khách hàng tiềm năng",
            bg="white",
            fg="#0f172a",
            font=("Segoe UI", 16, "bold"),
        ).pack(anchor="w")

        tk.Label(
            card,
            text="Tổng hợp dự đoán từ KNN, Logistic Regression & Random Forest — hỗ trợ dự đoán trực tiếp khách hàng mới",
            bg="white",
            fg="#475569",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(4, 14))

        has_saved = ec.has_saved_model("manual", "fe") or ec.has_saved_model("sklearn", "fe")
        save_note = (
            "• Đã phát hiện mô hình lưu sẵn trong saved_models/ — nhấn Tự cài hoặc Thư viện để tải dùng ngay không cần train lại."
            if has_saved
            else "• Lần đầu chạy sẽ huấn luyện 3 thuật toán và tự động lưu vào saved_models/ để lần sau tải dùng ngay."
        )
        notes = [
            save_note,
            "• Mỗi mô hình chọn siêu tham số trên Validation và đánh giá Test đúng 1 lần (muốn chạy lại nhấn 'Huấn luyện lại').",
            "• Tab 2 so sánh 3 mô hình đơn lẻ cùng Hard Voting và Weighted Soft Voting; đối chiếu Tự cài vs Sklearn.",
            "• Tab 3 cho nhập thông tin khách hàng mới (cho phép bỏ trống để so sánh thiếu vs đủ dữ liệu) và dự đoán hàng loạt CSV.",
        ]
        for line in notes:
            tk.Label(card, text=line, bg="white", fg="#334155", font=("Segoe UI", 10), justify="left").pack(
                anchor="w", pady=2
            )

        btn_row = tk.Frame(card, bg="white")
        btn_row.pack(anchor="w", pady=(18, 0))
        tk.Button(
            btn_row,
            text="▶ Chạy tự cài (From Scratch)",
            command=lambda: self.run_mode("manual"),
            bg="#2563eb",
            fg="white",
            activebackground="#1d4ed8",
            activeforeground="white",
            relief="flat",
            padx=18,
            pady=9,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        ).pack(side="left", padx=(0, 10))
        tk.Button(
            btn_row,
            text="▶ Chạy thư viện (Sklearn)",
            command=lambda: self.run_mode("sklearn"),
            bg="#0f766e",
            fg="white",
            activebackground="#115e59",
            activeforeground="white",
            relief="flat",
            padx=18,
            pady=9,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        ).pack(side="left")

    def _launch_child(self, script_path: Path, label: str):
        if not script_path.exists():
            messagebox.showerror("Không tìm thấy file", f"Không thấy file cho {label}:\n{script_path}")
            return
        try:
            subprocess.Popen([sys.executable, str(script_path)], cwd=str(ec.BASE_DIR))
        except Exception as exc:
            messagebox.showerror("Lỗi mở giao diện con", f"Không thể mở {label}:\n{exc}")

    def _on_preset_changed(self, _event=None):
        if self.current_mode is not None:
            self.run_mode(self.current_mode)

    def _retrain_current(self):
        if self.current_mode is None:
            return
        ec.get_preprocessor(force_refit=True)
        self.run_mode(self.current_mode, force_retrain=True)

    def run_mode(self, mode: str, force_retrain: bool = False):
        preset_key = self.preset_map[self.preset_var.get()]
        self.current_mode = mode

        if force_retrain:
            self.status_lbl.config(text="Đang huấn luyện lại 3 thuật toán và cập nhật file lưu...")
        elif ec.has_saved_model(mode, preset_key):
            self.status_lbl.config(text="Đang tải mô hình đã lưu từ saved_models/...")
        else:
            self.status_lbl.config(text="Đang chạy 3 thuật toán lần đầu và lưu mô hình...")
        self.update_idletasks()

        self.bundle = ec.run_ensemble(mode, preset_key, force_retrain=force_retrain)

        if hasattr(self, "welcome_frame") and self.welcome_frame.winfo_exists():
            self.welcome_frame.destroy()
            self.notebook.pack(fill="both", expand=True)

        for k, btn in self.mode_btns.items():
            if k == mode:
                btn.config(bg="#2563eb", fg="white")
            else:
                btn.config(bg="#e2e8f0", fg="#0f172a")

        self.btn_retrain.config(
            state="normal",
            bg="#fffbeb",
            fg="#b45309",
            relief="solid",
            bd=1,
        )

        src = self.bundle.get("last_source", "trained")
        ms = self.bundle.get("last_load_ms", 0.0)
        if src == "disk":
            src_txt = f"Tải từ saved_models ({ms:.0f} ms)"
        elif src == "ram":
            src_txt = "Cache RAM"
        else:
            src_txt = f"Vừa train & lưu ({ms / 1000:.2f}s)"

        self.status_lbl.config(
            text=(
                f"{self.bundle['mode_name']}  |  "
                f"{self.bundle['preset']['short']}  |  "
                f"{src_txt}"
            )
        )

        self._refresh_tab_voting()
        self._refresh_tab_compare()
        self._refresh_tab_report()
        if self.last_pred_res is not None:
            self._run_single_predict()

    # ---------------- REFRESH TAB 1 ----------------
    def _refresh_tab_voting(self):
        b = self.bundle
        models = b["models"]
        v_mod = models["voting"]
        v_te = v_mod["test"]
        cons = b["consensus"]

        best_single_key = max(("knn", "lr", "rf"), key=lambda k: models[k]["test"]["test_acc"])
        best_single = models[best_single_key]
        best_short = {"knn": "KNN", "lr": "Logistic", "rf": "RF"}[best_single_key]
        delta = v_te["test_acc"] - best_single["test"]["test_acc"]
        sign = "+" if delta >= 0 else ""

        self.kpi_labels["test_acc"][0].config(text=f"{v_te['test_acc']:.2f}%")
        self.kpi_labels["test_acc"][1].config(
            text=f"{sign}{delta:.2f}% so với {best_short} ({best_single['test']['test_acc']:.2f}%)"
        )

        self.kpi_labels["f1"][0].config(text=f"{v_te['f1']:.2f}%")
        self.kpi_labels["f1"][1].config(
            text=f"Precision: {v_te['precision']:.2f}%  |  Recall: {v_te['recall']:.2f}%"
        )

        gap = v_mod["train_acc"] - v_te["test_acc"]
        self.kpi_labels["val_acc"][0].config(text=f"{v_mod['val_acc']:.2f}%")
        self.kpi_labels["val_acc"][1].config(
            text=f"Train: {v_mod['train_acc']:.2f}%  |  Train - Test: {gap:+.2f}%"
        )

        self.kpi_labels["consensus"][0].config(text=f"{cons['unanimous_rate']:.2f}%")
        self.kpi_labels["consensus"][1].config(
            text=f"3/3: {cons['n_unanimous']} mẫu  |  Bất đồng 2-1: {cons['n_split']} mẫu"
        )

        self._draw_voting_charts()
        self._set_vote_filter(self.vote_filter)

    def _draw_voting_charts(self):
        for w in self.voting_chart_box.winfo_children():
            w.destroy()

        b = self.bundle
        cons = b["consensus"]
        cm = b["models"]["voting"]["test"]["cm"]

        fig = Figure(figsize=(5.6, 5.4), dpi=100, facecolor="white")
        gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.35], hspace=0.58)

        ax1 = fig.add_subplot(gs[0])
        cats = ["Bất đồng\n(2-1)", "Đồng thuận\n(3/3)"]
        ok_vals = [cons["n_split_ok"], cons["n_unanimous_ok"]]
        err_vals = [cons["n_split_err"], cons["n_unanimous_err"]]
        totals = [cons["n_split"], cons["n_unanimous"]]
        accs = [cons["split_acc"], cons["unanimous_acc"]]
        y_pos = np.arange(2)

        ax1.barh(y_pos, ok_vals, height=0.52, color="#10b981", label="Đúng")
        ax1.barh(y_pos, err_vals, left=ok_vals, height=0.52, color="#ef4444", label="Sai")
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(cats, fontsize=8.5, fontweight="bold", color="#1e293b")
        ax1.set_title("Hiệu quả theo mức đồng thuận (225 mẫu)", fontsize=9.5, fontweight="bold", color="#0f172a", pad=8)
        ax1.set_xlim(0, max(totals) * 1.48 + 8)
        ax1.grid(axis="x", linestyle="--", alpha=0.35)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        for i in range(2):
            ax1.text(
                totals[i] + 4,
                y_pos[i],
                f"{ok_vals[i]}/{totals[i]} ({accs[i]:.1f}%)",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
            )
        ax1.legend(loc="lower right", ncol=2, fontsize=8, frameon=True, facecolor="white", edgecolor="#e2e8f0")

        ax2 = fig.add_subplot(gs[1])
        ax2.imshow(cm, cmap="Blues", aspect="auto")
        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(["Dự đoán: 0\n(Không mua)", "Dự đoán: 1\n(Có mua)"], fontsize=8.5)
        ax2.set_yticklabels(["Thực tế: 0\n(Không mua)", "Thực tế: 1\n(Có mua)"], fontsize=8.5)
        ax2.set_title(
            f"Ma trận nhầm lẫn — Hard Voting (Test: {b['models']['voting']['test']['test_acc']:.2f}%)",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
            pad=8,
        )

        tags = [["TN", "FP"], ["FN", "TP"]]
        total_cm = cm.sum()
        thresh = cm.max() * 0.52
        for r in range(2):
            for c in range(2):
                val = int(cm[r, c])
                pct = val / total_cm * 100
                color = "white" if val > thresh else "#0f172a"
                ax2.text(
                    c,
                    r,
                    f"{tags[r][c]}\n{val} ({pct:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color=color,
                )

        fig.subplots_adjust(left=0.24, right=0.96, top=0.92, bottom=0.13)
        canvas = FigureCanvasTkAgg(fig, master=self.voting_chart_box)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _set_vote_filter(self, fkey: str):
        self.vote_filter = fkey
        for k, btn in self.filter_btns.items():
            if k == fkey:
                btn.config(bg="#2563eb", fg="white")
            else:
                btn.config(bg="#f1f5f9", fg="#334155")

        rows = self.bundle["sample_rows"]
        if fkey == "split":
            filtered = [r for r in rows if not r["unanimous"]]
        elif fkey == "ok":
            filtered = [r for r in rows if r["correct"]]
        elif fkey == "err":
            filtered = [r for r in rows if not r["correct"]]
        else:
            filtered = rows

        self.filtered_rows = filtered
        self.vote_tree.delete(*self.vote_tree.get_children())

        lbl_cls = {0: "0 (Không)", 1: "1 (Mua)"}
        for i, r in enumerate(filtered):
            tag = "err" if not r["correct"] else ("split_ok" if not r["unanimous"] else "ok")
            self.vote_tree.insert(
                "",
                "end",
                iid=str(i),
                values=(
                    f"#{r['idx'] + 1}",
                    lbl_cls[r["pred_knn"]],
                    lbl_cls[r["pred_lr"]],
                    lbl_cls[r["pred_rf"]],
                    f"{r['votes_0']} : {r['votes_1']}",
                    lbl_cls[r["pred_ens"]],
                    lbl_cls[r["actual"]],
                    "Đúng" if r["correct"] else "Sai",
                ),
                tags=(tag,),
            )

        if filtered:
            self.vote_tree.selection_set("0")
            self._show_row_detail(filtered[0])
        else:
            self.detail_probs_lbl.config(text="Không có mẫu nào khớp bộ lọc hiện tại.")
            self.detail_raw_lbl.config(text="")

    def _on_vote_row_select(self, _event=None):
        sel = self.vote_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self.filtered_rows):
            self._show_row_detail(self.filtered_rows[idx])

    def _show_row_detail(self, r: dict):
        status = "ĐÚNG" if r["correct"] else "SAI"
        consensus_txt = "Đồng thuận 3/3" if r["unanimous"] else "Bất đồng 2-1"
        self.detail_probs_lbl.config(
            text=(
                f"Mẫu Test #{r['idx'] + 1} ({consensus_txt} — {status})  |  "
                f"P(Mua): KNN={r['prob_knn']:.2f}, Logistic={r['prob_lr']:.2f}, "
                f"RF={r['prob_rf']:.2f}  →  TB={r['prob_avg']:.2f}"
            )
        )
        self.detail_raw_lbl.config(
            text=f"Đặc trưng gốc: {r['raw_summary']}" if r["raw_summary"] else ""
        )

    # ---------------- REFRESH TAB 2 ----------------
    def _populate_compare_table(self, matches: dict):
        b = self.bundle
        self.cmp_tree.delete(*self.cmp_tree.get_children())
        for mkey in MODEL_ORDER:
            m = b["models"][mkey]
            te = m["test"]
            m_rate = matches.get(mkey)
            match_txt = f"{m_rate:.2f}%" if m_rate is not None else "—"
            name_txt = f"★ {m['name']}" if mkey in ("voting", "wsoft") else m["name"]
            tag = mkey if mkey in ("voting", "wsoft") else "normal"
            self.cmp_tree.insert(
                "",
                "end",
                values=(
                    name_txt,
                    m["config"],
                    f"{m['train_acc']:.2f}",
                    f"{m['val_acc']:.2f}",
                    f"{te['test_acc']:.2f}",
                    f"{te['precision']:.2f}",
                    f"{te['recall']:.2f}",
                    f"{te['f1']:.2f}",
                    f"{te['test_ms']:.1f}",
                    match_txt,
                ),
                tags=(tag,),
            )

    def _refresh_tab_compare(self):
        b = self.bundle
        matches = ec.get_cached_match_rates(b["preset_key"])
        self.cmp_title_lbl.config(
            text=f"So sánh 5 cấu hình — {b['mode_name']} ({b['preset']['short']})"
        )
        self._populate_compare_table(matches)
        self._set_compare_subview(self.compare_subview)

    def _set_compare_subview(self, vkey: str):
        self.compare_subview = vkey
        for k, btn in self.cmp_view_btns.items():
            if k == vkey:
                btn.config(bg="#2563eb", fg="white")
            else:
                btn.config(bg="#f1f5f9", fg="#334155")

        if vkey == "metrics":
            self._draw_compare_metrics()
        elif vkey == "cm":
            self._draw_compare_cms()
        elif vkey == "man_vs_sk":
            self._draw_compare_manual_vs_sklearn()

    def _clear_compare_canvas(self):
        for w in self.compare_chart_box.winfo_children():
            w.destroy()

    def _draw_compare_metrics(self):
        self._clear_compare_canvas()
        models = self.bundle["models"]

        fig = Figure(figsize=(11.4, 4.1), dpi=100, facecolor="white")
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)

        metrics_cfg = [
            ("Test Acc", [models[k]["test"]["test_acc"] for k in MODEL_ORDER], "#2563eb"),
            ("Precision", [models[k]["test"]["precision"] for k in MODEL_ORDER], "#0ea5e9"),
            ("Recall", [models[k]["test"]["recall"] for k in MODEL_ORDER], "#10b981"),
            ("F1-Score", [models[k]["test"]["f1"] for k in MODEL_ORDER], "#7c3aed"),
        ]
        x = np.arange(len(MODEL_LABELS_2L))
        width = 0.19
        offsets = [-1.5, -0.5, 0.5, 1.5]

        all_vals = []
        for (mlabel, vals, color), off in zip(metrics_cfg, offsets):
            all_vals.extend(vals)
            bars = ax1.bar(x + off * width, vals, width=width, label=mlabel, color=color, edgecolor="white", linewidth=0.5)
            for bar, v in zip(bars, vals):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.5,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color="#1e293b",
                )

        ymin = max(0, int(min(all_vals) // 5) * 5 - 10)
        ax1.set_ylim(ymin, 104)
        ax1.set_xticks(x)
        ax1.set_xticklabels(MODEL_LABELS_2L, fontsize=8.2, fontweight="bold", color="#0f172a")
        ax1.set_ylabel("Phần trăm (%)", fontsize=9, color="#475569")
        ax1.set_title("Chỉ số đánh giá trên tập Test (225 mẫu)", fontsize=10, fontweight="bold", color="#0f172a", pad=22)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=8, frameon=False)

        split_cfg = [
            ("Train Acc", [models[k]["train_acc"] for k in MODEL_ORDER], "#94a3b8"),
            ("Val Acc", [models[k]["val_acc"] for k in MODEL_ORDER], "#f59e0b"),
            ("Test Acc", [models[k]["test"]["test_acc"] for k in MODEL_ORDER], "#2563eb"),
        ]
        w2 = 0.24
        off2 = [-1.0, 0.0, 1.0]
        vals2 = []
        for (slabel, vals, color), off in zip(split_cfg, off2):
            vals2.extend(vals)
            bars = ax2.bar(x + off * w2, vals, width=w2, label=slabel, color=color, edgecolor="white", linewidth=0.5)
            for bar, v in zip(bars, vals):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.5,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#1e293b",
                )

        ymin2 = max(0, int(min(vals2) // 5) * 5 - 10)
        ax2.set_ylim(ymin2, 104)
        ax2.set_xticks(x)
        ax2.set_xticklabels(MODEL_LABELS_2L, fontsize=8.2, fontweight="bold", color="#0f172a")
        ax2.set_ylabel("Accuracy (%)", fontsize=9, color="#475569")
        ax2.set_title("Độ tổng quát hóa: Train vs Validation vs Test", fontsize=10, fontweight="bold", color="#0f172a", pad=22)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8, frameon=False)

        fig.subplots_adjust(left=0.06, right=0.98, top=0.77, bottom=0.18, wspace=0.18)
        canvas = FigureCanvasTkAgg(fig, master=self.compare_chart_box)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _draw_compare_cms(self):
        self._clear_compare_canvas()
        models = self.bundle["models"]

        fig = Figure(figsize=(11.4, 3.9), dpi=100, facecolor="white")
        cmaps = {"knn": "Blues", "lr": "Oranges", "rf": "Greens", "voting": "Purples", "wsoft": "RdPu"}
        tags = [["TN", "FP"], ["FN", "TP"]]

        for idx, mkey in enumerate(MODEL_ORDER):
            ax = fig.add_subplot(1, 5, idx + 1)
            m = models[mkey]
            cm = m["test"]["cm"]
            total = cm.sum()
            ax.imshow(cm, cmap=cmaps[mkey], aspect="equal")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Đoán 0", "Đoán 1"], fontsize=8)
            ax.set_yticklabels(["Thật 0", "Thật 1"] if idx == 0 else ["", ""], fontsize=8)

            prefix = "★ " if mkey in ("voting", "wsoft") else ""
            ax.set_title(
                f"{prefix}{m['name']}\nAcc: {m['test']['test_acc']:.2f}% | F1: {m['test']['f1']:.2f}%",
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
                pad=7,
            )

            thresh = cm.max() * 0.52
            for r in range(2):
                for c in range(2):
                    val = int(cm[r, c])
                    pct = val / total * 100
                    color = "white" if val > thresh else "#0f172a"
                    ax.text(
                        c,
                        r,
                        f"{tags[r][c]}\n{val}\n({pct:.1f}%)",
                        ha="center",
                        va="center",
                        fontsize=8.2,
                        fontweight="bold",
                        color=color,
                    )

        fig.subplots_adjust(left=0.06, right=0.98, top=0.79, bottom=0.14, wspace=0.16)
        canvas = FigureCanvasTkAgg(fig, master=self.compare_chart_box)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _draw_compare_manual_vs_sklearn(self):
        self._clear_compare_canvas()
        preset_key = self.bundle["preset_key"]
        man, sk, matches = ec.get_both_modes(preset_key)
        self._populate_compare_table(matches)

        man_acc = [man["models"][k]["test"]["test_acc"] for k in MODEL_ORDER]
        sk_acc = [sk["models"][k]["test"]["test_acc"] for k in MODEL_ORDER]
        match_vals = [matches[k] for k in MODEL_ORDER]

        fig = Figure(figsize=(11.4, 4.1), dpi=100, facecolor="white")
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)

        x = np.arange(len(MODEL_LABELS_2L))
        w = 0.34
        b1 = ax1.bar(x - w / 2, man_acc, width=w, label="Tự cài (From Scratch)", color="#2563eb", edgecolor="white")
        b2 = ax1.bar(x + w / 2, sk_acc, width=w, label="Thư viện (Scikit-learn)", color="#10b981", edgecolor="white")
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.5,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    fontweight="bold",
                    color="#0f172a",
                )

        ymin = max(0, int(min(man_acc + sk_acc) // 5) * 5 - 10)
        ax1.set_ylim(ymin, 104)
        ax1.set_xticks(x)
        ax1.set_xticklabels(MODEL_LABELS_2L, fontsize=8.2, fontweight="bold", color="#0f172a")
        ax1.set_ylabel("Test Accuracy (%)", fontsize=9, color="#475569")
        ax1.set_title("So sánh Test Accuracy: Tự cài vs Thư viện", fontsize=10, fontweight="bold", color="#0f172a", pad=22)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.2, frameon=False)

        y_pos = np.arange(len(MODEL_LABELS_2L))
        bar_colors = [MODEL_COLORS[k] for k in MODEL_ORDER]
        bars = ax2.barh(y_pos, match_vals, height=0.52, color=bar_colors, alpha=0.9)
        ax2.invert_yaxis()
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(MODEL_LABELS_2L, fontsize=8.2, fontweight="bold", color="#0f172a")
        ax2.set_xlim(0, 118)
        ax2.set_xlabel("Tỷ lệ dự đoán trùng khớp trên tập Test (%)", fontsize=8.5, color="#475569")
        ax2.set_title("Độ tương đồng dự đoán Tự cài vs Sklearn", fontsize=10, fontweight="bold", color="#0f172a", pad=12)
        ax2.grid(axis="x", linestyle="--", alpha=0.35)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        for bar, v in zip(bars, match_vals):
            ax2.text(
                v + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.2f}%",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color="#0f172a",
            )

        fig.subplots_adjust(left=0.06, right=0.97, top=0.77, bottom=0.19, wspace=0.28)
        canvas = FigureCanvasTkAgg(fig, master=self.compare_chart_box)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    # ---------------- ACTIONS TAB 3 (DỰ ĐOÁN KHÁCH HÀNG MỚI) ----------------
    def _set_form_values(self, vals: dict):
        combo_prefixes = {
            "Gender": {0: "0 - Nam", 1: "1 - Nữ"},
            "LoyaltyProgram": {0: "0 - Không", 1: "1 - Có"},
            "ProductCategory": {
                0: "0 - Điện tử",
                1: "1 - Thời trang",
                2: "2 - Gia dụng",
                3: "3 - Sắc đẹp",
                4: "4 - Thể thao",
            },
        }
        for col, (var, kind) in self.input_vars.items():
            v = vals.get(col)
            if v is None or v == "":
                var.set("(Bỏ trống)" if kind == "combo" else "")
            elif kind == "combo":
                var.set(combo_prefixes[col].get(int(v), "(Bỏ trống)"))
            else:
                var.set(str(v))

    def _fill_sample_buyer(self):
        self._set_form_values({
            "Age": 28,
            "Gender": 0,
            "AnnualIncome": 128000,
            "NumberOfPurchases": 16,
            "ProductCategory": 2,
            "TimeSpentOnWebsite": 46.5,
            "LoyaltyProgram": 1,
            "DiscountsAvailed": 4,
        })

    def _fill_sample_nonbuyer(self):
        self._set_form_values({
            "Age": 58,
            "Gender": 1,
            "AnnualIncome": 38000,
            "NumberOfPurchases": 3,
            "ProductCategory": 0,
            "TimeSpentOnWebsite": 11.2,
            "LoyaltyProgram": 0,
            "DiscountsAvailed": 0,
        })

    def _drop_three_key_fields(self):
        for col in ("LoyaltyProgram", "DiscountsAvailed", "TimeSpentOnWebsite"):
            var, kind = self.input_vars[col]
            var.set("(Bỏ trống)" if kind == "combo" else "")

    def _clear_predict_form(self):
        self._set_form_values({})

    def _read_form_raw(self):
        raw = {}
        for col, (var, kind) in self.input_vars.items():
            txt = var.get().strip()
            if not txt or txt.startswith("(Bỏ trống)"):
                raw[col] = None
            elif kind == "combo":
                raw[col] = float(txt.split(" - ")[0])
            else:
                try:
                    raw[col] = float(txt.replace(",", ""))
                except ValueError:
                    messagebox.showwarning("Giá trị không hợp lệ", f"Ô '{col}' phải là số hợp lệ (hoặc bỏ trống).")
                    return None
        return raw

    def _run_single_predict(self):
        if self.bundle is None:
            messagebox.showinfo("Chưa chạy mô hình", "Hãy chọn 'Tự cài' hoặc 'Thư viện' ở thanh trên trước.")
            return

        raw = self._read_form_raw()
        if raw is None:
            return

        res = ec.predict_single_customer(self.bundle, raw)
        self.last_pred_res = res

        # Cập nhật banner kết quả
        is_buy = res["pred_hard"] == 1
        bg_b = "#ecfdf5" if is_buy else "#fef2f2"
        fg_b = "#065f46" if is_buy else "#991b1b"
        verdict = "DỰ ĐOÁN: CÓ MUA (1)" if is_buy else "DỰ ĐOÁN: KHÔNG MUA (0)"

        self.pred_banner.config(bg=bg_b)
        for child in self.pred_banner.winfo_children():
            child.config(bg=bg_b)
            for sub in child.winfo_children():
                if sub is not self.pred_conf_badge:
                    sub.config(bg=bg_b)

        self.pred_verdict_lbl.config(text=verdict, fg=fg_b)

        rel = res["reliability"]
        rel_bg = "#dcfce7" if rel == "Cao" else ("#fef3c7" if rel == "Trung bình" else "#fee2e2")
        rel_fg = "#166534" if rel == "Cao" else ("#92400e" if rel == "Trung bình" else "#991b1b")
        self.pred_conf_badge.config(
            text=f"Độ tin cậy: {rel} ({res['n_filled']}/8 ô)",
            bg=rel_bg,
            fg=rel_fg,
        )

        self.pred_sub_lbl.config(
            text=(
                f"Phiếu Hard Voting (0:1) = {res['votes_0']} : {res['votes_1']}   |   "
                f"Xác suất mua trung bình = {res['prob_avg'] * 100:.1f}%   |   "
                f"Phân tầng: {res['segment']}"
            ),
            fg="#1e293b",
        )
        self.pred_advice_lbl.config(
            text=f"Gợi ý hành động: {res['advice']}",
            fg="#0f766e" if is_buy else "#475569",
        )

        # Cập nhật giải thích 3 mô hình
        lbl_map = {0: "Không mua (0)", 1: "Có mua (1)"}
        for key, p_key, pr_key, e_key in [
            ("knn", "pred_knn", "prob_knn", "exp_knn"),
            ("lr", "pred_lr", "prob_lr", "exp_lr"),
            ("rf", "pred_rf", "prob_rf", "exp_rf"),
        ]:
            vote_lbl, exp_lbl = self.exp_rows[key]
            vote_lbl.config(
                text=f"{lbl_map[res[p_key]]}  |  P(Mua) = {res[pr_key] * 100:.1f}%",
                fg="#065f46" if res[p_key] == 1 else "#991b1b",
            )
            exp_lbl.config(text=res[e_key])

        self.wsoft_ref_lbl.config(
            text=(
                f"Tham khảo Weighted Soft Voting ({res['wsoft_cfg']}): "
                f"{lbl_map[res['pred_wsoft']]} (P = {res['prob_wsoft'] * 100:.1f}%)"
            )
        )

        # Cập nhật khung xử lý ô thiếu
        if res["n_missing"] == 0:
            miss_txt = (
                "Đủ cả 8/8 trường thông tin.\n"
                "Không cần điền giá trị mặc định từ tập Train.\n"
                "Dự đoán đang sử dụng toàn bộ dữ liệu thực tế của khách hàng."
            )
        else:
            lines = [
                f"Đang bỏ trống {res['n_missing']}/8 ô "
                f"({res['n_key_missing']} biến quan trọng, {res['n_noise_missing']} biến nhiễu):",
                "",
            ]
            for col, val, kind in res["missing_entries"]:
                imp_tag = "[Quan trọng]" if col in ec.KEY_FEATURES else "[Nhiễu - FE đã loại]"
                val_str = f"{val:,.0f}" if col == "AnnualIncome" else f"{val:.1f}"
                lines.append(f"• {col} → {val_str} ({kind}) {imp_tag}")
            miss_txt = "\n".join(lines)
        self._set_text_box(self.miss_text, miss_txt)

        # Cập nhật bảng đối chiếu với mốc đã ghim (nếu có)
        if self.pinned_pred_res is not None:
            self._render_pin_comparison()

    def _pin_current_prediction(self):
        if self.last_pred_res is None:
            self._run_single_predict()
        if self.last_pred_res is None:
            return
        self.pinned_pred_res = dict(self.last_pred_res)
        self._render_pin_comparison()

    def _render_pin_comparison(self):
        p0 = self.pinned_pred_res
        p1 = self.last_pred_res
        if p0 is None or p1 is None:
            return

        def fmt_lbl(v):
            return "Mua (1)" if v == 1 else "Không (0)"

        dp_k = (p1["prob_knn"] - p0["prob_knn"]) * 100
        dp_l = (p1["prob_lr"] - p0["prob_lr"]) * 100
        dp_r = (p1["prob_rf"] - p0["prob_rf"]) * 100
        dp_a = (p1["prob_avg"] - p0["prob_avg"]) * 100
        changed = "ĐỔI NHÃN!" if p1["pred_hard"] != p0["pred_hard"] else "Giữ nguyên"

        self.pin_tree.delete(*self.pin_tree.get_children())
        rows = [
            ("Kết quả nhãn", fmt_lbl(p0["pred_hard"]), fmt_lbl(p1["pred_hard"]), changed, "hi"),
            ("Voting P(Mua)", f"{p0['prob_avg']*100:.1f}%", f"{p1['prob_avg']*100:.1f}%", f"{dp_a:+.1f}%", "hi"),
            ("Số ô đã điền", f"{p0['n_filled']}/8", f"{p1['n_filled']}/8", f"{p1['n_filled'] - p0['n_filled']:+d}", ""),
            ("KNN P(Mua)", f"{p0['prob_knn']*100:.1f}%", f"{p1['prob_knn']*100:.1f}%", f"{dp_k:+.1f}%", ""),
            ("Logistic P(Mua)", f"{p0['prob_lr']*100:.1f}%", f"{p1['prob_lr']*100:.1f}%", f"{dp_l:+.1f}%", ""),
            ("RF P(Mua)", f"{p0['prob_rf']*100:.1f}%", f"{p1['prob_rf']*100:.1f}%", f"{dp_r:+.1f}%", ""),
        ]
        for m, v0, v1, d, tag in rows:
            self.pin_tree.insert("", "end", values=(m, v0, v1, d), tags=(tag,) if tag else ())

        self.pin_note_lbl.config(
            text=f"Độ tin cậy: {p0['reliability']} → {p1['reliability']}",
            fg="#1e3a8a",
        )

    def _run_batch_csv(self):
        if self.bundle is None:
            messagebox.showinfo("Chưa chạy mô hình", "Hãy chọn 'Tự cài' hoặc 'Thư viện' ở thanh trên trước.")
            return

        path_str = filedialog.askopenfilename(
            title="Chọn file CSV danh sách khách hàng",
            initialdir=str(ec.BASE_DIR),
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path_str:
            return

        try:
            res_df, summary = ec.predict_batch_csv(self.bundle, Path(path_str))
        except Exception as exc:
            messagebox.showerror("Lỗi đọc file CSV", f"Không thể dự đoán file này:\n{exc}")
            return

        self.batch_df = res_df
        self.btn_export_csv.config(state="normal", bg="#0f766e", fg="white")

        acc_part = f"  |  Độ chính xác: {summary['acc']:.2f}%" if summary["acc"] is not None else ""
        self.csv_status_lbl.config(
            text=(
                f"Đã dự đoán {summary['n_rows']} khách: "
                f"{summary['n_buy']} Có mua / {summary['n_not_buy']} Không mua"
                f" (có {summary['n_rows_with_missing']} dòng thiếu ô){acc_part}"
            )
        )
        self._open_batch_preview(res_df, summary, Path(path_str).name)

    def _open_batch_preview(self, res_df, summary: dict, filename: str):
        win = tk.Toplevel(self)
        win.title(f"Kết quả dự đoán hàng loạt — {filename}")
        win.geometry("1020x520")
        win.configure(bg="#f8fafc")

        top = tk.Frame(win, bg="white", padx=14, pady=10)
        top.pack(fill="x")
        acc_txt = f"  |  Khớp nhãn gốc: {summary['acc']:.2f}%" if summary["acc"] is not None else ""
        tk.Label(
            top,
            text=(
                f"File: {filename}  |  Tổng: {summary['n_rows']} khách  |  "
                f"Có mua: {summary['n_buy']}  |  Không mua: {summary['n_not_buy']}{acc_txt}"
            ),
            bg="white",
            fg="#0f172a",
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left")

        tk.Button(
            top,
            text="Xuất file CSV kết quả",
            command=self._export_batch_csv,
            bg="#0f766e",
            fg="white",
            relief="flat",
            padx=12,
            pady=5,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="right")

        wrap = tk.Frame(win, bg="white", padx=10, pady=10)
        wrap.pack(fill="both", expand=True)

        show_cols = [
            c
            for c in (
                "Age",
                "AnnualIncome",
                "NumberOfPurchases",
                "LoyaltyProgram",
                "DiscountsAvailed",
                "SoOThieu",
                "KNN_Pred",
                "LR_Pred",
                "RF_Pred",
                "Voting_Pred",
                "XacSuatMua_%",
                "DoTinCay",
                "PhanTang",
            )
            if c in res_df.columns
        ]
        tree = ttk.Treeview(wrap, columns=show_cols, show="headings", style="Main.Treeview")
        for c in show_cols:
            tree.heading(c, text=c)
            tree.column(c, width=82 if c != "PhanTang" else 115, anchor="center", stretch=True)

        for _, r in res_df.head(300).iterrows():
            vals = [f"{r[c]:,.0f}" if c == "AnnualIncome" and np.notna(r[c]) else r[c] for c in show_cols]
            tree.insert("", "end", values=vals)

        sb = ttk.Scrollbar(wrap, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def _export_batch_csv(self):
        if self.batch_df is None:
            return
        save_path = filedialog.asksaveasfilename(
            title="Lưu file kết quả dự đoán",
            initialdir=str(ec.BASE_DIR),
            defaultextension=".csv",
            initialfile="ket_qua_du_doan_voting.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not save_path:
            return
        self.batch_df.to_csv(save_path, index=False, encoding="utf-8-sig")
        messagebox.showinfo("Xuất file thành công", f"Đã lưu kết quả tại:\n{save_path}")

    # ---------------- REFRESH TAB 4 (BÁO CÁO CHI TIẾT) ----------------
    def _refresh_tab_report(self):
        self._select_report_model(self.report_model)

    def _select_report_model(self, mkey: str):
        self.report_model = mkey
        for k, btn in self.report_btns.items():
            if k == mkey:
                btn.config(bg="#2563eb", fg="white")
            else:
                btn.config(bg="#e2e8f0", fg="#0f172a")

        b = self.bundle
        m = b["models"][mkey]
        te = m["test"]
        cm = te["cm"]
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

        saved_path = b.get("model_path", "")
        saved_name = Path(saved_path).name if saved_path else "—"
        saved_kb = b.get("model_size_kb", 0.0)
        saved_at = b.get("saved_at", "—")
        persist_notes = {
            "knn": "Phi tham số (Lazy Learning): lưu (best_metric, best_k) cùng tập tham chiếu (X_train, y_train).",
            "lr": "Lưu vector trọng số w, hệ số chặn b và siêu tham số (learning_rate / best_epoch).",
            "rf": "Lưu toàn bộ K cây quyết định (cấu trúc nút, ngưỡng chia, nút lá) đã huấn luyện.",
            "voting": "Tổng hợp bỏ phiếu đa số (>= 2/3) từ 3 mô hình đã lưu ở trên.",
            "wsoft": "Lưu trọng số (KNN:LR:RF) và ngưỡng phân loại tối ưu tìm trên tập Validation.",
        }

        lines = [
            f"MÔ HÌNH   : {m['name']}",
            f"CHẾ ĐỘ    : {b['mode_name']}",
            f"DỮ LIỆU   : {b['preset']['label']}",
            f"CẤU HÌNH  : {m['config']}",
            f"FILE LƯU  : saved_models/{saved_name} ({saved_kb:.1f} KB | lưu lúc {saved_at})",
            f"LƯU TRỮ   : {persist_notes.get(mkey, '')}",
            f"TẬP MẪU   : Train = {b['n_train']} | Val = {b['n_val']} | Test = {b['n_test']} (chạy Test 1 lần)",
            "-" * 74,
            f"Train Acc : {m['train_acc']:.2f}%",
            f"Val Acc   : {m['val_acc']:.2f}%",
            f"Test Acc  : {te['test_acc']:.2f}%   |   Precision: {te['precision']:.2f}%   |   Recall: {te['recall']:.2f}%   |   F1: {te['f1']:.2f}%",
            f"Confusion : TN = {tn}   FP = {fp}   FN = {fn}   TP = {tp}",
            f"Thời gian : Test = {te['test_ms']:.2f} ms",
            "-" * 74,
            "CLASSIFICATION REPORT (Tập Test):",
            "",
            te["report"],
        ]
        if mkey == "voting":
            cons = b["consensus"]
            lines.extend([
                "-" * 74,
                "TÓM TẮT HARD VOTING (BỎ PHIẾU ĐA SỐ >= 2/3):",
                f"  - Đồng thuận 3/3 : {cons['n_unanimous']}/{cons['n_total']} mẫu ({cons['unanimous_rate']:.2f}%), chính xác {cons['unanimous_acc']:.2f}%.",
                f"  - Bất đồng 2-1   : {cons['n_split']}/{cons['n_total']} mẫu, chính xác {cons['split_acc']:.2f}%.",
            ])
        elif mkey == "wsoft":
            lines.extend([
                "-" * 74,
                "TÓM TẮT WEIGHTED SOFT VOTING:",
                f"  - Trọng số (KNN:LR:RF) và ngưỡng tối ưu được tìm hoàn toàn trên tập Validation ({m['config']}).",
                "  - Hữu ích khi độ chính xác 3 mô hình chênh nhau lớn (như trên bộ Gốc hoặc PCA).",
            ])

        self._set_text_box(self.report_text, "\n".join(lines))


if __name__ == "__main__":
    app = MainEnsembleApp()
    app.mainloop()
