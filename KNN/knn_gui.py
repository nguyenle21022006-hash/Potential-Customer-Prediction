import sys
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import knn_manual as km
import knn_sklearn as ks

matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

STEP_LABELS = [
    "1. Train",
    "2. Chọn K (Val)",
    "3. Val #1",
    "4. Val #2",
    "5. Val #3",
    "6. Val #4",
    "7. Kết quả Test",
]


class KNNApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("KNN - Dự đoán khách hàng mua hàng")
        self.geometry("1180x730")
        self.minsize(980, 620)
        self.configure(bg="#f8fafc")

        self.dataset_map = {label: key for key, (label, _) in km.DATASETS.items()}
        self.dataset_var = tk.StringVar(value=km.DATASETS["fe_scaled"][0])

        self.val_cache = {}
        self.val_bundle = None
        self.compare_df = None
        self.current_mode = None
        self.current_step = 0
        self.is_playing = False
        self.after_id = None

        self.mode_btns = {}
        self.step_btns = []

        self._build_ui()
        self._show_welcome()

    def _build_ui(self):
        top = tk.Frame(self, bg="white", padx=18, pady=12)
        top.pack(fill="x")
        tk.Frame(self, bg="#e2e8f0", height=1).pack(fill="x")

        tk.Label(top, text="KNN", bg="white", fg="#0f172a", font=("Segoe UI", 14, "bold")).pack(side="left", padx=(0, 14))

        tk.Label(top, text="Dữ liệu:", bg="white", fg="#475569", font=("Segoe UI", 9)).pack(side="left")
        ttk.Combobox(
            top,
            textvariable=self.dataset_var,
            values=list(self.dataset_map.keys()),
            state="readonly",
            width=36,
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(6, 16))

        for mode_key, text in [
            ("manual", "KNN tự cài"),
            ("sklearn", "KNN thư viện (sklearn)"),
        ]:
            btn = tk.Button(
                top,
                text=text,
                command=lambda m=mode_key: self.start_mode(m),
                bg="#e2e8f0",
                fg="#0f172a",
                activebackground="#2563eb",
                activeforeground="white",
                relief="flat",
                padx=16,
                pady=7,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
            )
            btn.pack(side="left", padx=4)
            self.mode_btns[mode_key] = btn

        nav = tk.Frame(self, bg="#f1f5f9", padx=16, pady=8)
        nav.pack(fill="x")
        tk.Frame(self, bg="#e2e8f0", height=1).pack(fill="x")

        self.btn_prev = tk.Button(
            nav, text="◀ Trước", command=self.prev_step,
            bg="white", fg="#0f172a", disabledforeground="#94a3b8", relief="solid", bd=1,
            padx=10, pady=4, font=("Segoe UI", 9), cursor="hand2", state="disabled",
        )
        self.btn_prev.pack(side="left", padx=(0, 4))

        self.btn_play = tk.Button(
            nav, text="▶ Tự chạy", command=self.toggle_play,
            bg="#e2e8f0", fg="#475569", disabledforeground="#94a3b8", relief="flat",
            padx=12, pady=5, font=("Segoe UI", 9, "bold"), cursor="hand2", state="disabled",
        )
        self.btn_play.pack(side="left", padx=4)

        self.btn_next = tk.Button(
            nav, text="Tiếp ▶", command=self.next_step,
            bg="white", fg="#0f172a", disabledforeground="#94a3b8", relief="solid", bd=1,
            padx=10, pady=4, font=("Segoe UI", 9), cursor="hand2", state="disabled",
        )
        self.btn_next.pack(side="left", padx=(4, 14))

        steps_wrap = tk.Frame(nav, bg="#f1f5f9")
        steps_wrap.pack(side="left", fill="x", expand=True)
        for i, label in enumerate(STEP_LABELS):
            b = tk.Button(
                steps_wrap,
                text=label,
                command=lambda idx=i: self.go_to_step(idx, pause=True),
                bg="white",
                fg="#334155",
                disabledforeground="#94a3b8",
                relief="flat",
                padx=10,
                pady=5,
                font=("Segoe UI", 9),
                cursor="hand2",
                state="disabled",
            )
            b.pack(side="left", padx=2)
            self.step_btns.append(b)

        self.body = tk.Frame(self, bg="#f8fafc", padx=16, pady=12)
        self.body.pack(fill="both", expand=True)

    def _stop_timer(self):
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None

    def _clear_body(self):
        for w in self.body.winfo_children():
            w.destroy()

    def _show_welcome(self):
        self._clear_body()
        box = tk.Frame(self.body, bg="white", padx=28, pady=24, highlightbackground="#e2e8f0", highlightthickness=1)
        box.place(relx=0.5, rely=0.45, anchor="center")

        tk.Label(box, text="KNN - Dự đoán khả năng mua hàng", bg="white", fg="#0f172a", font=("Segoe UI", 13, "bold")).pack(anchor="w")
        msg = (
            "Chọn bộ dữ liệu rồi bấm KNN tự cài hoặc KNN thư viện để chạy.\n"
            "Bước 1 đến 6 chạy trên Train và Validation, bước 7 dự đoán trên tập Test.\n"
            "Có thể bấm Trước / Tiếp hoặc chọn thẳng từng bước ở thanh trên để xem lại."
        )
        tk.Label(box, text=msg, bg="white", fg="#334155", font=("Segoe UI", 10), justify="left").pack(anchor="w", pady=(8, 0))

    def start_mode(self, mode_key: str):
        self._stop_timer()
        self.current_mode = mode_key
        for k, b in self.mode_btns.items():
            b.configure(bg="#2563eb" if k == mode_key else "#e2e8f0", fg="white" if k == mode_key else "#0f172a")

        ds_key = self.dataset_map[self.dataset_var.get()]
        cache_key = (mode_key, ds_key)
        if cache_key not in self.val_cache:
            if mode_key == "manual":
                self.val_cache[cache_key] = km.fit_and_validate_manual(ds_key, n_demo=4)
            else:
                self.val_cache[cache_key] = ks.fit_and_validate_sklearn(ds_key, n_demo=4)
        self.val_bundle = self.val_cache[cache_key]

        for b in self.step_btns:
            b.configure(state="normal")
        self.btn_prev.configure(state="normal")
        self.btn_next.configure(state="normal")
        self.btn_play.configure(state="normal")

        self.is_playing = True
        self._update_play_btn()
        self.go_to_step(0, pause=False)

    def _update_play_btn(self):
        if self.is_playing:
            self.btn_play.configure(text="⏸ Tạm dừng", bg="#d97706", fg="white")
        else:
            self.btn_play.configure(text="▶ Tự chạy", bg="#16a34a", fg="white")

    def toggle_play(self):
        if self.val_bundle is None:
            return
        if self.is_playing:
            self.is_playing = False
            self._stop_timer()
            self._update_play_btn()
        else:
            self.is_playing = True
            self._update_play_btn()
            if self.current_step >= len(STEP_LABELS) - 1:
                self.go_to_step(0, pause=False)
            else:
                self._schedule_next()

    def prev_step(self):
        if self.val_bundle is not None and self.current_step > 0:
            self.go_to_step(self.current_step - 1, pause=True)

    def next_step(self):
        if self.val_bundle is not None and self.current_step < len(STEP_LABELS) - 1:
            self.go_to_step(self.current_step + 1, pause=True)

    def _schedule_next(self):
        self._stop_timer()
        if not self.is_playing:
            return
        if self.current_step < len(STEP_LABELS) - 1:
            self.after_id = self.after(1400, lambda: self.go_to_step(self.current_step + 1, pause=False))
        else:
            self.is_playing = False
            self._update_play_btn()

    def go_to_step(self, step_idx: int, pause: bool = True):
        if self.val_bundle is None:
            return
        if pause:
            self.is_playing = False
            self._stop_timer()
            self._update_play_btn()

        self.current_step = step_idx

        for i, b in enumerate(self.step_btns):
            if i == step_idx:
                b.configure(bg="#2563eb", fg="white", font=("Segoe UI", 9, "bold"))
            else:
                b.configure(bg="white", fg="#334155", font=("Segoe UI", 9))

        self.btn_prev.configure(state="normal" if step_idx > 0 else "disabled")
        self.btn_next.configure(state="normal" if step_idx < len(STEP_LABELS) - 1 else "disabled")

        if step_idx == 0:
            self._render_train_step()
        elif step_idx == 1:
            self._render_val_step()
        elif 2 <= step_idx <= 5:
            self._render_val_sample_step(step_idx - 2)
        else:
            self._render_final_test_step()

        if self.is_playing:
            self._schedule_next()

    def _make_step_layout(self, fig: Figure, step_title: str, info_text: str):
        self._clear_body()

        left = tk.Frame(self.body, bg="white", highlightbackground="#e2e8f0", highlightthickness=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        canvas = FigureCanvasTkAgg(fig, master=left)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        right = tk.Frame(self.body, bg="white", width=360, highlightbackground="#e2e8f0", highlightthickness=1)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(
            right, text=step_title, bg="#f8fafc", fg="#0f172a",
            font=("Segoe UI", 11, "bold"), anchor="w", padx=14, pady=10,
        ).pack(fill="x")
        tk.Frame(right, bg="#e2e8f0", height=1).pack(fill="x")

        txt = tk.Text(right, font=("Segoe UI", 10), bg="white", fg="#1e293b", relief="flat", wrap="word", padx=14, pady=12, spacing2=3)
        txt.insert("1.0", info_text)
        txt.configure(state="disabled")
        txt.pack(fill="both", expand=True)

    def _render_train_step(self):
        vb = self.val_bundle
        data = vb["data"]
        X2, y = data["X_train_2d"], data["y_train"]

        fig = Figure(figsize=(7.5, 5.4), dpi=100)
        ax = fig.add_subplot(111)
        ax.scatter(X2[y == 0, 0], X2[y == 0, 1], c="#3b82f6", alpha=0.5, s=24, label=f"Không mua (0): {(y == 0).sum()}")
        ax.scatter(X2[y == 1, 0], X2[y == 1, 1], c="#22c55e", alpha=0.5, s=24, label=f"Có mua (1): {(y == 1).sum()}")
        ax.set_title("Giai đoạn 1: Tập Train (chiếu 2D)", fontsize=11, fontweight="bold")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)
        fig.tight_layout()

        if vb["mode"] == "manual":
            info = (
                f"Dữ liệu: {data['label']}\n"
                f"Tập Train: {len(y)} mẫu, {data['X_train'].shape[1]} đặc trưng\n\n"
                f"KNN là thuật toán học lười (lazy learning) không có bước học tham số, "
                f"nên giai đoạn Train chỉ lưu lại dữ liệu đầu vào để dùng khi tính khoảng cách."
            )
        else:
            info = (
                f"Dữ liệu: {data['label']}\n"
                f"Tập Train: {len(y)} mẫu, {data['X_train'].shape[1]} đặc trưng\n\n"
                f"Dùng KNeighborsClassifier của scikit-learn, gọi fit(X_train, y_train) "
                f"để lưu tập Train trước khi tìm K láng giềng gần nhất."
            )
        self._make_step_layout(fig, "Bước 1: Giai đoạn Train", info)

    def _render_val_step(self):
        vb = self.val_bundle
        df_t = vb["tuning_df"]

        fig = Figure(figsize=(7.5, 5.4), dpi=100)
        ax = fig.add_subplot(111)
        ax.plot(df_t["K"], df_t["Euclidean Val Acc (%)"], marker="o", color="#2563eb", linewidth=2, label="Euclidean")
        ax.plot(df_t["K"], df_t["Manhattan Val Acc (%)"], marker="s", color="#ea580c", linewidth=2, label="Manhattan")
        ax.scatter([vb["best_k"]], [vb["val_acc"]], s=220, marker="*", color="#dc2626", zorder=5, label=f"Tốt nhất: {vb['best_metric']}, K={vb['best_k']}")
        ax.set_title("Validation Accuracy theo K và công thức khoảng cách", fontsize=11, fontweight="bold")
        ax.set_xlabel("K")
        ax.set_ylabel("Val Accuracy (%)")
        ax.set_xticks(df_t["K"].tolist())
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)
        fig.tight_layout()

        lines = [
            f"Thử Euclidean và Manhattan với nhiều giá trị K trên tập Validation ({len(vb['data']['y_val'])} mẫu):\n",
        ]
        for row in df_t.itertuples(index=False):
            lines.append(f"K = {row[0]:2d} | Euclidean: {row[1]:5.2f}% | Manhattan: {row[2]:5.2f}%")
        lines.append(f"\nChọn cấu hình tốt nhất: {vb['best_metric']}, K = {vb['best_k']} (Val Acc: {vb['val_acc']:.2f}%)")
        self._make_step_layout(fig, "Bước 2: Chọn K trên Validation", "\n".join(lines))

    def _render_val_sample_step(self, demo_idx: int):
        vb = self.val_bundle
        data = vb["data"]
        tr = vb["demo_traces"][demo_idx]
        X2_tr, y_tr = data["X_train_2d"], data["y_train"]
        pt = data["X_val_2d"][tr["val_idx"]]
        nb_idx = tr["neighbor_idx"]
        nb_pts = X2_tr[nb_idx]
        nb_lbls = tr["neighbor_labels"]

        fig = Figure(figsize=(7.5, 5.4), dpi=100)
        ax = fig.add_subplot(111)
        ax.scatter(X2_tr[y_tr == 0, 0], X2_tr[y_tr == 0, 1], c="#94a3b8", alpha=0.22, s=18, label="Train: Lớp 0")
        ax.scatter(X2_tr[y_tr == 1, 0], X2_tr[y_tr == 1, 1], c="#86efac", alpha=0.28, s=18, label="Train: Lớp 1")

        for nb_p, lbl in zip(nb_pts, nb_lbls):
            col = "#2563eb" if lbl == 0 else "#16a34a"
            ax.plot([pt[0], nb_p[0]], [pt[1], nb_p[1]], linestyle="--", linewidth=1.6, color=col)
            ax.scatter([nb_p[0]], [nb_p[1]], c=col, s=90, edgecolors="black", linewidths=1, zorder=4)

        ax.scatter([pt[0]], [pt[1]], c="#dc2626", marker="*", s=280, edgecolors="black", linewidths=0.8, zorder=5, label=f"Mẫu Val #{tr['val_idx'] + 1}")

        ok = tr["pred"] == tr["actual"]
        ax.set_title(
            f"Mẫu Val #{tr['val_idx'] + 1}: Dự đoán {km.CLASS_NAMES[tr['pred']]} | Thực tế {km.CLASS_NAMES[tr['actual']]} ({'Đúng' if ok else 'Sai'})",
            fontsize=10,
            fontweight="bold",
            color="#15803d" if ok else "#b91c1c",
        )
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.25)
        fig.tight_layout()

        nb_text = "\n".join(
            f"{rank}. Train #{idx:<3d} | d = {dist:.3f} | nhãn {lbl}"
            for rank, (idx, dist, lbl) in enumerate(zip(nb_idx, tr["neighbor_dist"], nb_lbls), 1)
        )
        vote_info = (
            f"Đếm phiếu ({vb['best_k']} láng giềng):\n"
            f"Không mua (0): {tr['votes_0']} phiếu\n"
            f"Có mua (1): {tr['votes_1']} phiếu"
            if vb["mode"] == "manual"
            else f"Xác suất từ predict_proba():\n"
                 f"P(0) = {(1 - tr['prob_1']) * 100:.1f}%\n"
                 f"P(1) = {tr['prob_1'] * 100:.1f}%"
        )
        info = (
            f"Mẫu Validation #{tr['val_idx'] + 1} ({vb['best_metric']}, K = {vb['best_k']})\n\n"
            f"{vb['best_k']} láng giềng gần nhất trong Train:\n{nb_text}\n\n"
            f"{vote_info}\n\n"
            f"Dự đoán: {km.CLASS_NAMES[tr['pred']]}\n"
            f"Thực tế: {km.CLASS_NAMES[tr['actual']]}\n"
            f"Kết quả: {'Đúng' if ok else 'Sai'}"
        )
        self._make_step_layout(fig, f"Bước {demo_idx + 3}: Xem thử mẫu Val #{tr['val_idx'] + 1}", info)

    def _render_final_test_step(self):
        vb = self.val_bundle
        data = vb["data"]
        te = km.evaluate_test_once(vb)
        match_rate = km.get_match_rate(vb["dataset_key"])
        self._clear_body()

        cards = tk.Frame(self.body, bg="#f8fafc")
        cards.pack(fill="x", pady=(0, 10))
        for i in range(4):
            cards.columnconfigure(i, weight=1)

        match_val = f"{match_rate:.2f}%" if match_rate is not None else "Chưa chạy bản kia"
        other = "sklearn" if vb["mode"] == "manual" else "tự cài"
        kpis = [
            ("Val Accuracy", f"{vb['val_acc']:.2f}%", f"{vb['best_metric']}, K = {vb['best_k']}", "#2563eb"),
            ("Test Accuracy", f"{te['test_acc']:.2f}%", f"Đúng {int((te['pred_test'] == data['y_test']).sum())}/{len(data['y_test'])} mẫu", "#16a34a"),
            ("F1-Score (lớp 1)", f"{te['f1']:.2f}%", f"Precision {te['precision']:.1f}% | Recall {te['recall']:.1f}%", "#7c3aed"),
            (f"Khớp với {other}", match_val, f"Thời gian Test: {te['test_ms']:.1f} ms", "#0f766e"),
        ]
        for i, (t, v, s, c) in enumerate(kpis):
            card = tk.Frame(cards, bg="white", padx=14, pady=10, highlightbackground="#e2e8f0", highlightthickness=1)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))
            tk.Label(card, text=t, bg="white", fg="#64748b", font=("Segoe UI", 9)).pack(anchor="w")
            tk.Label(card, text=v, bg="white", fg=c, font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=2)
            tk.Label(card, text=s, bg="white", fg="#475569", font=("Segoe UI", 8)).pack(anchor="w")

        nb = ttk.Notebook(self.body)
        nb.pack(fill="both", expand=True)

        tab1 = tk.Frame(nb, bg="white")
        tab2 = tk.Frame(nb, bg="white")
        tab3 = tk.Frame(nb, bg="white")
        nb.add(tab1, text="  Biểu đồ & Confusion Matrix  ")
        nb.add(tab2, text="  Báo cáo & 10 mẫu Test  ")
        nb.add(tab3, text="  So sánh 3 bộ dữ liệu  ")

        fig = Figure(figsize=(11, 4.4), dpi=100)
        ax1 = fig.add_subplot(121)
        df_t = vb["tuning_df"]
        ax1.plot(df_t["K"], df_t["Euclidean Val Acc (%)"], marker="o", color="#2563eb", label="Euclidean")
        ax1.plot(df_t["K"], df_t["Manhattan Val Acc (%)"], marker="s", color="#ea580c", label="Manhattan")
        ax1.scatter([vb["best_k"]], [vb["val_acc"]], s=180, marker="*", color="#dc2626", zorder=5)
        ax1.set_title("Validation Accuracy theo K", fontsize=11, fontweight="bold")
        ax1.set_xlabel("K")
        ax1.set_ylabel("Accuracy (%)")
        ax1.set_xticks(df_t["K"].tolist())
        ax1.legend(fontsize=8.5)
        ax1.grid(alpha=0.25)

        ax2 = fig.add_subplot(122)
        cm = te["cm"]
        im = ax2.imshow(cm, cmap="Blues")
        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(km.CLASS_NAMES)
        ax2.set_yticklabels(km.CLASS_NAMES)
        ax2.set_xlabel("Dự đoán")
        ax2.set_ylabel("Thực tế")
        ax2.set_title(f"Confusion Matrix - Test ({vb['best_metric']}, K={vb['best_k']})", fontsize=11, fontweight="bold")
        for r in range(2):
            for c_i in range(2):
                ax2.text(c_i, r, str(cm[r, c_i]), ha="center", va="center", fontsize=13, fontweight="bold",
                         color="white" if cm[r, c_i] > cm.max() / 2 else "black")
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=tab1)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=8)

        left2 = tk.Frame(tab2, bg="white", padx=12, pady=10)
        left2.pack(side="left", fill="both", expand=True)
        right2 = tk.Frame(tab2, bg="white", padx=12, pady=10)
        right2.pack(side="right", fill="both", expand=True)

        tk.Label(left2, text="Classification Report (Tập Test)", bg="white", fg="#0f172a", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))
        tn, fp, fn, tp = cm.ravel()
        rep_txt = tk.Text(left2, font=("Consolas", 9), bg="#f8fafc", fg="#0f172a", relief="flat", padx=10, pady=10)
        mode_lbl = "KNN tự cài" if vb["mode"] == "manual" else "KNN thư viện (sklearn)"
        rep_txt.insert(
            "1.0",
            f"Mô hình: {mode_lbl}\n"
            f"Dữ liệu: {data['label']} ({data['X_train'].shape[1]} đặc trưng)\n"
            f"TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}\n\n"
            f"{te['report']}"
        )
        rep_txt.configure(state="disabled")
        rep_txt.pack(fill="both", expand=True)

        tk.Label(right2, text="10 mẫu Test đầu tiên", bg="white", fg="#0f172a", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))
        cols10 = ["STT", "Thực tế", "Dự đoán", "P(Có mua)", "Khớp"]
        t10 = ttk.Treeview(right2, columns=cols10, show="headings", height=11)
        for c_name in cols10:
            t10.heading(c_name, text=c_name)
            t10.column(c_name, width=92, anchor="center")
        for i in range(min(10, len(data["y_test"]))):
            act = int(data["y_test"][i])
            prd = int(te["pred_test"][i])
            prb = float(te["prob_test"][i])
            t10.insert("", "end", values=[i + 1, km.CLASS_NAMES[act], km.CLASS_NAMES[prd], f"{prb * 100:.1f}%", "Đúng" if act == prd else "Sai"])
        t10.pack(fill="both", expand=True)

        self._build_compare_tab(tab3)

    def _build_compare_tab(self, parent):
        for w in parent.winfo_children():
            w.destroy()

        if self.compare_df is None:
            wrap = tk.Frame(parent, bg="white")
            wrap.place(relx=0.5, rely=0.45, anchor="center")
            tk.Label(
                wrap,
                text="Bấm nút bên dưới để so sánh KNN trên 3 bộ dữ liệu (Gốc, PCA, Feature Engineering).",
                bg="white", fg="#475569", font=("Segoe UI", 10),
            ).pack(pady=(0, 10))
            tk.Button(
                wrap,
                text="So sánh 3 bộ dữ liệu",
                command=lambda: self._load_compare_and_render(parent),
                bg="#2563eb", fg="white", relief="flat",
                padx=14, pady=8, font=("Segoe UI", 9, "bold"), cursor="hand2",
            ).pack()
            return

        df_c = self.compare_df
        top3 = tk.Frame(parent, bg="white", padx=12, pady=8)
        top3.pack(fill="x")
        cols_c = list(df_c.columns)
        tc = ttk.Treeview(top3, columns=cols_c, show="headings", height=4)
        for c_name in cols_c:
            tc.heading(c_name, text=c_name)
            tc.column(c_name, width=180 if c_name == "Bộ dữ liệu" else 110, anchor="center")
        for row in df_c.itertuples(index=False):
            tc.insert("", "end", values=list(row))
        tc.pack(fill="x")

        fig_c = Figure(figsize=(10, 3.0), dpi=100)
        ax_c = fig_c.add_subplot(111)
        x = np.arange(len(df_c))
        w = 0.25
        for offset, col_name, color in [
            (-w, "Val Acc (%)", "#60a5fa"),
            (0, "Tự cài Test Acc (%)", "#2563eb"),
            (w, "F1-Score (%)", "#16a34a"),
        ]:
            bars = ax_c.bar(x + offset, df_c[col_name], width=w, label=col_name, color=color)
            for bar in bars:
                h = bar.get_height()
                ax_c.text(bar.get_x() + bar.get_width() / 2, h + 1, f"{h:.1f}%", ha="center", fontsize=8)
        ax_c.set_xticks(x)
        ax_c.set_xticklabels(df_c["Bộ dữ liệu"])
        ax_c.set_ylim(0, 108)
        ax_c.set_ylabel("Tỷ lệ (%)")
        ax_c.legend(fontsize=8.5)
        ax_c.grid(axis="y", alpha=0.25)
        fig_c.tight_layout()

        canvas_c = FigureCanvasTkAgg(fig_c, master=parent)
        canvas_c.draw()
        canvas_c.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=(0, 8))

    def _load_compare_and_render(self, parent):
        self.compare_df = ks.compare_all_datasets()
        self._build_compare_tab(parent)


if __name__ == "__main__":
    app = KNNApp()
    app.mainloop()
