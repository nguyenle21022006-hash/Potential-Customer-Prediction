from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensemble_core as ec

matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

MODEL_ORDER = ["knn", "lr", "rf", "voting"]
MODEL_COLORS = {
    "knn": "#2563eb",
    "lr": "#f59e0b",
    "rf": "#10b981",
    "voting": "#7c3aed",
}


class MainEnsembleApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Dự đoán khách hàng tiềm năng - Hệ thống tổng hợp (Voting)")
        self.geometry("1280x800")
        self.minsize(1080, 680)
        self.configure(bg="#f8fafc")

        self.preset_map = {cfg["label"]: key for key, cfg in ec.DATASET_PRESETS.items()}
        self.preset_var = tk.StringVar(value=ec.DATASET_PRESETS["fe"]["label"])

        self.current_mode = None
        self.bundle = None
        self.vote_filter = "all"
        self.compare_subview = "metrics"
        self.report_model = "voting"
        self.filtered_rows = []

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
            padding=(18, 9),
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
            rowheight=32,
            font=("Segoe UI", 10),
            borderwidth=0,
        )
        style.configure(
            "Cmp.Treeview.Heading",
            background="#f1f5f9",
            foreground="#0f172a",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padding=(6, 7),
        )
        style.map(
            "Cmp.Treeview",
            background=[("selected", "#dbeafe")],
            foreground=[("selected", "#0f172a")],
        )

    def _build_ui(self):
        # Thanh tiêu đề và chọn chế độ chạy
        top = tk.Frame(self, bg="white", padx=18, pady=12)
        top.pack(fill="x")
        tk.Frame(self, bg="#e2e8f0", height=1).pack(fill="x")

        title_wrap = tk.Frame(top, bg="white")
        title_wrap.pack(side="left", padx=(0, 16))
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

        # Thanh mở các giao diện con + trạng thái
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

        for key, (label, path) in ec.CHILD_APPS.items():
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
        self.tab_report = tk.Frame(self.notebook, bg="#f8fafc")

        self.notebook.add(self.tab_voting, text="  1. Tổng hợp bỏ phiếu (Voting)  ")
        self.notebook.add(self.tab_compare, text="  2. So sánh mô hình  ")
        self.notebook.add(self.tab_report, text="  3. Báo cáo chi tiết  ")

        self._build_tab_voting()
        self._build_tab_compare()
        self._build_tab_report()

    def _build_tab_voting(self):
        # 4 thẻ KPI
        kpi_row = tk.Frame(self.tab_voting, bg="#f8fafc")
        kpi_row.pack(fill="x", pady=(10, 10))
        for col in range(4):
            kpi_row.columnconfigure(col, weight=1, uniform="kpi")

        kpi_specs = [
            ("test_acc", "Test Accuracy (Voting)", "#2563eb"),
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

        # Khung chia 2 bên: trái là biểu đồ, phải là bảng phiếu bầu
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

        # Thanh chi tiết mẫu đang chọn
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

    def _build_tab_compare(self):
        # Bảng so sánh phía trên
        tbl_card = tk.Frame(
            self.tab_compare,
            bg="white",
            highlightbackground="#e2e8f0",
            highlightthickness=1,
            padx=14,
            pady=10,
        )
        tbl_card.pack(fill="x", pady=(10, 10))

        hdr = tk.Frame(tbl_card, bg="white")
        hdr.pack(fill="x", pady=(0, 8))
        self.cmp_title_lbl = tk.Label(
            hdr,
            text="Bảng so sánh 3 thuật toán đơn lẻ và Voting Ensemble",
            bg="white",
            fg="#0f172a",
            font=("Segoe UI", 11, "bold"),
        )
        self.cmp_title_lbl.pack(side="left")

        vbar = tk.Frame(hdr, bg="white")
        vbar.pack(side="right")
        for vkey, vlabel in [
            ("metrics", "Biểu đồ chỉ số"),
            ("cm", "4 Ma trận nhầm lẫn"),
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
        self.cmp_tree = ttk.Treeview(tbl_card, columns=cols, show="headings", height=4, style="Cmp.Treeview")
        col_specs = [
            ("model", "Mô hình", 155, "w"),
            ("config", "Cấu hình tối ưu (chọn trên Val)", 240, "w"),
            ("train", "Train (%)", 82, "center"),
            ("val", "Val (%)", 82, "center"),
            ("test", "Test (%)", 86, "center"),
            ("prec", "Precision (%)", 96, "center"),
            ("rec", "Recall (%)", 86, "center"),
            ("f1", "F1-Score (%)", 96, "center"),
            ("ms", "Test (ms)", 84, "center"),
            ("match", "Khớp SK (%)", 92, "center"),
        ]
        for cid, text, w, anchor in col_specs:
            self.cmp_tree.heading(cid, text=text)
            self.cmp_tree.column(cid, width=w, anchor=anchor, stretch=True)

        self.cmp_tree.tag_configure("normal", background="#ffffff")
        self.cmp_tree.tag_configure("voting", background="#eff6ff", foreground="#1e3a8a")
        self.cmp_tree.pack(fill="x")

        # Khung biểu đồ so sánh phía dưới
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
            ("voting", "Voting Ensemble"),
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
            text="Tổng hợp kết quả dự đoán bằng bỏ phiếu đa số (Hard Voting) từ 3 thuật toán con",
            bg="white",
            fg="#475569",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(4, 14))

        notes = [
            "• Chọn bộ dữ liệu và nhấn 'Chạy tự cài' hoặc 'Chạy thư viện (sklearn)' để chạy cả 3 thuật toán từ các module con.",
            "• Mỗi thuật toán tự chọn siêu tham số tối ưu trên Validation và chỉ đánh giá Test đúng 1 lần duy nhất (lưu cache).",
            "• Tab 1 xem kết quả bỏ phiếu & chi tiết phiếu bầu từng khách hàng; Tab 2 so sánh trực quan cả 4 mô hình.",
            "• Có thể mở riêng từng giao diện con (EDA, KNN, Logistic, Random Forest) ngay ở thanh công cụ phía trên.",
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
            text="▶ Chạy thư viện (sklearn)",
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

    def run_mode(self, mode: str):
        preset_key = self.preset_map[self.preset_var.get()]
        self.current_mode = mode

        self.status_lbl.config(text="Đang chạy 3 thuật toán và tổng hợp bỏ phiếu...")
        self.update_idletasks()

        self.bundle = ec.run_ensemble(mode, preset_key)

        if hasattr(self, "welcome_frame") and self.welcome_frame.winfo_exists():
            self.welcome_frame.destroy()
            self.notebook.pack(fill="both", expand=True)

        for k, btn in self.mode_btns.items():
            if k == mode:
                btn.config(bg="#2563eb", fg="white")
            else:
                btn.config(bg="#e2e8f0", fg="#0f172a")

        self.status_lbl.config(
            text=(
                f"Chế độ: {self.bundle['mode_name']}  |  "
                f"Dữ liệu: {self.bundle['preset']['short']}  |  "
                f"Test: 1 lần (đã lưu cache)"
            )
        )

        self._refresh_tab_voting()
        self._refresh_tab_compare()
        self._refresh_tab_report()

    # ---------------- TAB 1: VOTING ----------------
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

        # Biểu đồ 1: Độ chính xác khi đồng thuận 3/3 vs bất đồng 2-1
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

        # Biểu đồ 2: Ma trận nhầm lẫn của Voting Ensemble
        ax2 = fig.add_subplot(gs[1])
        ax2.imshow(cm, cmap="Blues", aspect="auto")
        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(["Dự đoán: 0\n(Không mua)", "Dự đoán: 1\n(Có mua)"], fontsize=8.5)
        ax2.set_yticklabels(["Thực tế: 0\n(Không mua)", "Thực tế: 1\n(Có mua)"], fontsize=8.5)
        ax2.set_title(
            f"Ma trận nhầm lẫn — Voting (Test Acc: {b['models']['voting']['test']['test_acc']:.2f}%)",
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

    # ---------------- TAB 2: SO SÁNH MÔ HÌNH ----------------
    def _refresh_tab_compare(self):
        b = self.bundle
        preset_key = b["preset_key"]
        matches = ec.get_cached_match_rates(preset_key)

        self.cmp_title_lbl.config(
            text=f"So sánh 4 mô hình — {b['mode_name']} ({b['preset']['short']})"
        )

        self.cmp_tree.delete(*self.cmp_tree.get_children())
        for mkey in MODEL_ORDER:
            m = b["models"][mkey]
            te = m["test"]
            m_rate = matches.get(mkey)
            match_txt = f"{m_rate:.2f}%" if m_rate is not None else "—"
            name_txt = f"★ {m['name']}" if mkey == "voting" else m["name"]
            tag = "voting" if mkey == "voting" else "normal"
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
        b = self.bundle
        models = b["models"]
        labels_2l = ["KNN", "Logistic\nRegression", "Random\nForest", "Voting\nEnsemble"]

        fig = Figure(figsize=(11.4, 4.3), dpi=100, facecolor="white")
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)

        # Biểu đồ 1: Nhóm chỉ số trên tập Test (Test Acc, Precision, Recall, F1)
        metrics_cfg = [
            ("Test Acc", [models[k]["test"]["test_acc"] for k in MODEL_ORDER], "#2563eb"),
            ("Precision", [models[k]["test"]["precision"] for k in MODEL_ORDER], "#0ea5e9"),
            ("Recall", [models[k]["test"]["recall"] for k in MODEL_ORDER], "#10b981"),
            ("F1-Score", [models[k]["test"]["f1"] for k in MODEL_ORDER], "#7c3aed"),
        ]
        x = np.arange(len(labels_2l))
        width = 0.19
        offsets = [-1.5, -0.5, 0.5, 1.5]

        all_vals = []
        for (mlabel, vals, color), off in zip(metrics_cfg, offsets):
            all_vals.extend(vals)
            bars = ax1.bar(x + off * width, vals, width=width, label=mlabel, color=color, edgecolor="white", linewidth=0.6)
            for bar, v in zip(bars, vals):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.6,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#1e293b",
                )

        ymin = max(0, int(min(all_vals) // 5) * 5 - 10)
        ax1.set_ylim(ymin, 104)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels_2l, fontsize=8.5, fontweight="bold", color="#0f172a")
        ax1.set_ylabel("Phần trăm (%)", fontsize=9, color="#475569")
        ax1.set_title("Chỉ số đánh giá trên tập Test (225 mẫu)", fontsize=10, fontweight="bold", color="#0f172a", pad=22)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=4,
            fontsize=8,
            frameon=False,
        )

        # Biểu đồ 2: Khả năng tổng quát hóa (Train vs Val vs Test)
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
            bars = ax2.bar(x + off * w2, vals, width=w2, label=slabel, color=color, edgecolor="white", linewidth=0.6)
            for bar, v in zip(bars, vals):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.6,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#1e293b",
                )

        ymin2 = max(0, int(min(vals2) // 5) * 5 - 10)
        ax2.set_ylim(ymin2, 104)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels_2l, fontsize=8.5, fontweight="bold", color="#0f172a")
        ax2.set_ylabel("Accuracy (%)", fontsize=9, color="#475569")
        ax2.set_title("Độ tổng quát hóa: Train vs Validation vs Test", fontsize=10, fontweight="bold", color="#0f172a", pad=22)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=3,
            fontsize=8,
            frameon=False,
        )

        fig.subplots_adjust(left=0.06, right=0.98, top=0.77, bottom=0.17, wspace=0.18)
        canvas = FigureCanvasTkAgg(fig, master=self.compare_chart_box)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _draw_compare_cms(self):
        self._clear_compare_canvas()
        b = self.bundle
        models = b["models"]

        fig = Figure(figsize=(11.4, 4.1), dpi=100, facecolor="white")
        cmaps = {"knn": "Blues", "lr": "Oranges", "rf": "Greens", "voting": "Purples"}
        tags = [["TN", "FP"], ["FN", "TP"]]

        for idx, mkey in enumerate(MODEL_ORDER):
            ax = fig.add_subplot(1, 4, idx + 1)
            m = models[mkey]
            cm = m["test"]["cm"]
            total = cm.sum()
            ax.imshow(cm, cmap=cmaps[mkey], aspect="equal")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Dự đoán 0", "Dự đoán 1"], fontsize=8.5)
            ax.set_yticklabels(["Thực tế 0", "Thực tế 1"] if idx == 0 else ["", ""], fontsize=8.5)

            prefix = "★ " if mkey == "voting" else ""
            ax.set_title(
                f"{prefix}{m['name']}\nAcc: {m['test']['test_acc']:.2f}% | F1: {m['test']['f1']:.2f}%",
                fontsize=9.5,
                fontweight="bold",
                color="#0f172a",
                pad=8,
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
                        fontsize=9,
                        fontweight="bold",
                        color=color,
                    )

        fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.14, wspace=0.18)
        canvas = FigureCanvasTkAgg(fig, master=self.compare_chart_box)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _draw_compare_manual_vs_sklearn(self):
        self._clear_compare_canvas()
        preset_key = self.bundle["preset_key"]

        # đảm bảo có đủ cả 2 chế độ (mỗi chế độ chỉ chạy Test 1 lần nhờ cache)
        man, sk, matches = ec.get_both_modes(preset_key)

        # cập nhật lại cột Khớp SK (%) trong bảng trên
        self.cmp_tree.delete(*self.cmp_tree.get_children())
        for mkey in MODEL_ORDER:
            m = self.bundle["models"][mkey]
            te = m["test"]
            m_rate = matches.get(mkey)
            name_txt = f"★ {m['name']}" if mkey == "voting" else m["name"]
            tag = "voting" if mkey == "voting" else "normal"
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
                    f"{m_rate:.2f}%" if m_rate is not None else "—",
                ),
                tags=(tag,),
            )

        labels_2l = ["KNN", "Logistic\nRegression", "Random\nForest", "Voting\nEnsemble"]
        man_acc = [man["models"][k]["test"]["test_acc"] for k in MODEL_ORDER]
        sk_acc = [sk["models"][k]["test"]["test_acc"] for k in MODEL_ORDER]
        match_vals = [matches[k] for k in MODEL_ORDER]

        fig = Figure(figsize=(11.4, 4.3), dpi=100, facecolor="white")
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)

        x = np.arange(len(labels_2l))
        w = 0.34
        b1 = ax1.bar(x - w / 2, man_acc, width=w, label="Tự cài (From Scratch)", color="#2563eb", edgecolor="white")
        b2 = ax1.bar(x + w / 2, sk_acc, width=w, label="Thư viện (Scikit-learn)", color="#10b981", edgecolor="white")
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.6,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#0f172a",
                )

        ymin = max(0, int(min(man_acc + sk_acc) // 5) * 5 - 10)
        ax1.set_ylim(ymin, 104)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels_2l, fontsize=8.5, fontweight="bold", color="#0f172a")
        ax1.set_ylabel("Test Accuracy (%)", fontsize=9, color="#475569")
        ax1.set_title("So sánh Test Accuracy: Tự cài vs Thư viện", fontsize=10, fontweight="bold", color="#0f172a", pad=22)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            fontsize=8.2,
            frameon=False,
        )

        # Biểu đồ 2: Tỷ lệ khớp nhãn dự đoán giữa Tự cài và Sklearn
        y_pos = np.arange(len(labels_2l))
        bar_colors = [MODEL_COLORS[k] for k in MODEL_ORDER]
        bars = ax2.barh(y_pos, match_vals, height=0.52, color=bar_colors, alpha=0.9)
        ax2.invert_yaxis()
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(labels_2l, fontsize=8.5, fontweight="bold", color="#0f172a")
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
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
            )

        fig.subplots_adjust(left=0.06, right=0.97, top=0.77, bottom=0.19, wspace=0.30)
        canvas = FigureCanvasTkAgg(fig, master=self.compare_chart_box)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    # ---------------- TAB 3: BÁO CÁO CHI TIẾT ----------------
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

        lines = [
            f"MÔ HÌNH   : {m['name']}",
            f"CHẾ ĐỘ    : {b['mode_name']}",
            f"DỮ LIỆU   : {b['preset']['label']}",
            f"CẤU HÌNH  : {m['config']}",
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
                "TÓM TẮT CƠ CHẾ BỎ PHIẾU (HARD VOTING):",
                "  - Kết hợp 3 mô hình độc lập: KNN, Logistic Regression và Random Forest.",
                "  - Với mỗi khách hàng, tổng số phiếu lớp 1 >= 2 thì dự đoán Có mua (1), ngược lại Không mua (0).",
                f"  - Đồng thuận 3/3 : {cons['n_unanimous']}/{cons['n_total']} mẫu ({cons['unanimous_rate']:.2f}%), chính xác {cons['unanimous_acc']:.2f}%.",
                f"  - Bất đồng 2-1   : {cons['n_split']}/{cons['n_total']} mẫu, chính xác {cons['split_acc']:.2f}%.",
            ])

        self.report_text.configure(state="normal")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("1.0", "\n".join(lines))
        self.report_text.configure(state="disabled")


if __name__ == "__main__":
    app = MainEnsembleApp()
    app.mainloop()
