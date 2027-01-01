import sys
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import logistic_regression_experiment as lre
import logistic_regression_manual as lrm
import logistic_regression_sklearn as lrs

matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

DATA_DIR = Path(__file__).resolve().parent.parent / "dataset"

STEP_LABELS = [
    "1. Train & Loss",
    "2. Trọng số w, b",
    "3. Sigmoid (Val)",
    "4. Val #1",
    "5. Val #2",
    "6. Val #3",
    "7. Kết quả Test",
]


class LogisticApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Logistic Regression - Dự đoán khách hàng mua hàng")
        self.geometry("1220x740")
        self.minsize(1000, 620)
        self.configure(bg="#f8fafc")

        self.dataset_map = {label: key for key, (label, _) in lrm.DATASETS.items()}
        self.dataset_var = tk.StringVar(value=lrm.DATASETS["fe_scaled"][0])
        self.lr_var = tk.StringVar(value="0.1")
        self.epoch_var = tk.StringVar(value="1000")

        self.val_cache = {}
        self.val_bundle = None
        self.compare_df = None
        self.method_cmp_cache = {}
        self.current_mode = None
        self.current_step = 0
        self.is_playing = False
        self.after_id = None

        self.mode_btns = {}
        self.step_btns = []

        self._build_ui()
        self._show_welcome()

    def _build_ui(self):
        top = tk.Frame(self, bg="white", padx=16, pady=10)
        top.pack(fill="x")
        tk.Frame(self, bg="#e2e8f0", height=1).pack(fill="x")

        tk.Label(top, text="Logistic Regression", bg="white", fg="#0f172a", font=("Segoe UI", 14, "bold")).pack(side="left", padx=(0, 12))

        tk.Label(top, text="Dữ liệu:", bg="white", fg="#475569", font=("Segoe UI", 9)).pack(side="left")
        ttk.Combobox(
            top,
            textvariable=self.dataset_var,
            values=list(self.dataset_map.keys()),
            state="readonly",
            width=30,
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(5, 8))

        tk.Label(top, text="LR:", bg="white", fg="#475569", font=("Segoe UI", 9)).pack(side="left")
        ttk.Entry(top, textvariable=self.lr_var, width=5, font=("Segoe UI", 9)).pack(side="left", padx=(4, 8))

        tk.Label(top, text="Epoch:", bg="white", fg="#475569", font=("Segoe UI", 9)).pack(side="left")
        ttk.Entry(top, textvariable=self.epoch_var, width=5, font=("Segoe UI", 9)).pack(side="left", padx=(4, 10))

        for mode_key, text in [
            ("manual", "Full-batch"),
            ("minibatch", "Mini-batch + ES"),
            ("sklearn", "Thư viện (sklearn)"),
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
                padx=12,
                pady=6,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
            )
            btn.pack(side="left", padx=3)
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

        tk.Label(box, text="Logistic Regression - Dự đoán khả năng mua hàng", bg="white", fg="#0f172a", font=("Segoe UI", 13, "bold")).pack(anchor="w")
        msg = (
            "Chọn bộ dữ liệu, Learning rate, Epoch rồi bấm Full-batch, Mini-batch + ES hoặc Thư viện (sklearn) để chạy.\n"
            "Bước 1 đến 6 chạy trên Train và Validation (Loss, trọng số w/b, Sigmoid và 3 mẫu Val), bước 7 dự đoán tập Test 1 lần.\n"
            "Ở bước 7 có tab riêng để so sánh trực tiếp Full-batch, Mini-batch + Early Stopping và Sklearn."
        )
        tk.Label(box, text=msg, bg="white", fg="#334155", font=("Segoe UI", 10), justify="left").pack(anchor="w", pady=(8, 0))

    def _parse_params(self):
        lr = float(self.lr_var.get())
        epochs = int(self.epoch_var.get())
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("Learning rate phải lớn hơn 0.")
        if not 1 <= epochs <= 20000:
            raise ValueError("Epoch phải từ 1 đến 20000.")
        return lr, epochs

    def start_mode(self, mode_key: str):
        self._stop_timer()
        try:
            lr, epochs = self._parse_params()
        except Exception as exc:
            messagebox.showerror("Tham số chưa hợp lệ", str(exc), parent=self)
            return

        self.current_mode = mode_key
        for k, b in self.mode_btns.items():
            b.configure(bg="#2563eb" if k == mode_key else "#e2e8f0", fg="white" if k == mode_key else "#0f172a")

        ds_key = self.dataset_map[self.dataset_var.get()]
        cache_key = (mode_key, ds_key, round(lr, 6), epochs)
        if cache_key not in self.val_cache:
            data, feats = lrm.load_data(DATA_DIR, lrm.DATASETS[ds_key][1])
            if mode_key == "manual":
                self.val_cache[cache_key] = lrm.fit_and_validate_manual(data, feats, ds_key, learning_rate=lr, epochs=epochs, n_demo=3)
            elif mode_key == "minibatch":
                self.val_cache[cache_key] = lre.fit_and_validate_minibatch(
                    data, feats, ds_key, learning_rate=lr, epochs=epochs,
                    batch_size=lre.BATCH_SIZE, patience=lre.PATIENCE, seed=lre.SEED, n_demo=3,
                )
            else:
                self.val_cache[cache_key] = lrs.fit_and_validate_sklearn(data, feats, ds_key, learning_rate=lr, epochs=epochs, n_demo=3)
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
            self._render_train_loss_step()
        elif step_idx == 1:
            self._render_weights_step()
        elif step_idx == 2:
            self._render_sigmoid_val_step()
        elif 3 <= step_idx <= 5:
            self._render_val_sample_step(step_idx - 3)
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

        right = tk.Frame(self.body, bg="white", width=380, highlightbackground="#e2e8f0", highlightthickness=1)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(
            right, text=step_title, bg="#f8fafc", fg="#0f172a",
            font=("Segoe UI", 11, "bold"), anchor="w", padx=14, pady=10,
        ).pack(fill="x")
        tk.Frame(right, bg="#e2e8f0", height=1).pack(fill="x")

        scroll = ttk.Scrollbar(right)
        scroll.pack(side="right", fill="y")
        txt = tk.Text(
            right, font=("Consolas", 9), bg="white", fg="#1e293b",
            relief="flat", wrap="word", padx=12, pady=10, spacing2=2,
            yscrollcommand=scroll.set,
        )
        txt.insert("1.0", info_text)
        txt.configure(state="disabled")
        txt.pack(side="left", fill="both", expand=True)
        scroll.configure(command=txt.yview)

    # Bước 1: Quá trình huấn luyện & đường Loss
    def _render_train_loss_step(self):
        vb = self.val_bundle
        X_tr, y_tr = vb["data"]["train"]
        _, y_va = vb["data"]["val"]

        fig = Figure(figsize=(7.6, 5.4), dpi=100)
        ax = fig.add_subplot(111)

        if vb["mode"] in ("manual", "minibatch"):
            h = vb["history"]
            ax.plot(h[:, 0], h[:, 1], color="#2563eb", linewidth=2, label="Train Loss")
            ax.plot(h[:, 0], h[:, 2], color="#ea580c", linewidth=2, label="Validation Loss")
            be = vb["best_epoch"]
            ax.scatter([be], [vb["val_loss"]], s=200, marker="*", color="#dc2626", zorder=5, label=f"Best Epoch = {be}")
            ax.axvline(be, color="#dc2626", linestyle="--", alpha=0.6)
            if vb["mode"] == "minibatch" and vb.get("early_stopped"):
                ax.axvline(vb["epochs_run"], color="#7c3aed", linestyle=":", linewidth=1.8, label=f"Early Stop = {vb['epochs_run']}")
            title_mode = "Mini-batch + Early Stopping" if vb["mode"] == "minibatch" else "Full-batch Gradient Descent"
            ax.set_title(f"Train Loss và Validation Loss ({title_mode})", fontsize=11, fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Binary Cross-Entropy Loss")
            ax.legend(fontsize=8.5)
            ax.grid(alpha=0.25)

            e1 = vb["epoch1_trace"]
            extra_mb = (
                f"Batch size = {vb['batch_size']} | Patience = {vb['patience']}\n"
                f"Epoch đã chạy = {vb['epochs_run']}/{vb['epochs']} ({'Early Stopping' if vb['early_stopped'] else 'Đủ epoch'})\n"
                f"Tổng số lần cập nhật w, b = {vb['updates']}\n\n"
                if vb["mode"] == "minibatch"
                else "\n"
            )
            info = (
                f"Dữ liệu : {vb['dataset_label']}\n"
                f"Tập Train: {len(y_tr)} mẫu, {X_tr.shape[1]} đặc trưng\n"
                f"Tập Val  : {len(y_va)} mẫu\n"
                f"LR = {vb['learning_rate']} | Max Epochs = {vb['epochs']}\n"
                f"{extra_mb}"
                f"Minh họa Epoch 1:\n"
                f"  Train Loss = {e1['loss']:.6f}\n"
                f"  db = {e1['db']:.6f} -> b mới = {e1['new_b']:.6f}\n"
                f"  Val Loss = {e1['val_loss']:.6f}\n\n"
                f"Chọn mô hình có Val Loss thấp nhất:\n"
                f"  Best Epoch = {be}\n"
                f"  Train Loss = {vb['train_loss']:.4f}\n"
                f"  Val Loss   = {vb['val_loss']:.4f}\n"
                f"  Val Acc    = {vb['val_acc']:.2f}%\n"
                f"  Thời gian  = {vb['train_ms']:.1f} ms"
            )
        else:
            bars = ax.bar(["Train Loss", "Validation Loss"], [vb["train_loss"], vb["val_loss"]], color=["#2563eb", "#ea580c"], width=0.45)
            for bar in bars:
                h_val = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h_val + 0.012, f"{h_val:.4f}", ha="center", fontsize=10, fontweight="bold")
            ax.set_ylim(0, max(vb["train_loss"], vb["val_loss"]) * 1.25)
            ax.set_ylabel("Binary Cross-Entropy Loss")
            ax.set_title(f"Loss sau khi tối ưu bằng L-BFGS ({vb['iterations']} vòng)", fontsize=11, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)

            info = (
                f"Dữ liệu : {vb['dataset_label']}\n"
                f"Tập Train: {len(y_tr)} mẫu, {X_tr.shape[1]} đặc trưng\n"
                f"Tập Val  : {len(y_va)} mẫu\n\n"
                f"Dùng LogisticRegression(solver='lbfgs') của scikit-learn "
                f"để tối ưu trực tiếp trọng số w và bias b trên tập Train.\n\n"
                f"Số vòng lặp hội tụ: {vb['iterations']}\n"
                f"Train Loss : {vb['train_loss']:.4f}\n"
                f"Val Loss   : {vb['val_loss']:.4f}\n"
                f"Val Acc    : {vb['val_acc']:.2f}%\n"
                f"Thời gian  : {vb['train_ms']:.1f} ms"
            )

        fig.tight_layout()
        self._make_step_layout(fig, "Bước 1: Huấn luyện & Theo dõi Loss", info)

    # Bước 2: Trọng số w và bias b
    def _render_weights_step(self):
        vb = self.val_bundle
        feats = vb["features"]
        w = vb["w"]
        order = np.argsort(w)
        sorted_feats = [feats[i] for i in order]
        sorted_w = w[order]

        fig = Figure(figsize=(7.6, 5.4), dpi=100)
        ax = fig.add_subplot(111)
        colors = ["#16a34a" if val >= 0 else "#dc2626" for val in sorted_w]
        bars = ax.barh(sorted_feats, sorted_w, color=colors)
        ax.axvline(0, color="#334155", linewidth=1)
        for bar, val in zip(bars, sorted_w):
            offset = 0.03 if val >= 0 else -0.03
            ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", ha="left" if val >= 0 else "right", fontsize=8.5)
        ax.set_title(f"Trọng số w của các đặc trưng (bias b = {vb['b']:.4f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Giá trị trọng số w")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()

        lines = [
            f"Mô hình: {vb['mode_name']}",
            f"Bias b = {vb['b']:.6f}\n",
            "Danh sách trọng số w (sắp theo độ lớn):",
        ]
        for idx in np.argsort(np.abs(w))[::-1]:
            lines.append(f"  {feats[idx]:<20s}: {w[idx]: .6f}")
        lines.append("\nÝ nghĩa dấu trọng số:")
        lines.append("w > 0: tăng xác suất khách mua hàng (1)")
        lines.append("w < 0: giảm xác suất khách mua hàng (0)")
        self._make_step_layout(fig, "Bước 2: Trọng số w và Bias b", "\n".join(lines))

    # Bước 3: Đường cong Sigmoid trên tập Validation
    def _render_sigmoid_val_step(self):
        vb = self.val_bundle
        _, y_va = vb["data"]["val"]
        z_va = vb["val_z"]
        p_va = vb["val_prob"]
        pred_va = vb["val_pred"]

        fig = Figure(figsize=(7.6, 5.4), dpi=100)
        ax = fig.add_subplot(111)
        z_grid = np.linspace(min(z_va.min(), -5) - 0.5, max(z_va.max(), 5) + 0.5, 250)
        ax.plot(z_grid, lrm.sigmoid(z_grid), color="#334155", linewidth=2, label="Hàm Sigmoid")
        ax.axhline(0.5, color="#dc2626", linestyle="--", linewidth=1.2, label="Ngưỡng 0.5")
        ax.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.2)
        ax.scatter(z_va[y_va == 0], p_va[y_va == 0], c="#2563eb", alpha=0.55, s=26, label="Val thực tế: 0")
        ax.scatter(z_va[y_va == 1], p_va[y_va == 1], c="#16a34a", alpha=0.55, s=26, label="Val thực tế: 1")
        ax.set_title("Đường cong Sigmoid và phân bố tập Validation", fontsize=11, fontweight="bold")
        ax.set_xlabel("z = X @ w + b")
        ax.set_ylabel("Xác suất P(Có mua = 1)")
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.25)
        fig.tight_layout()

        n_ok = int((pred_va == y_va).sum())
        info = (
            f"Đánh giá tập Validation ({len(y_va)} mẫu):\n\n"
            f"Quy tắc phân loại:\n"
            f"  P(1) = 1 / (1 + exp(-z))\n"
            f"  Nếu P(1) >= 0.5 (tức z >= 0) -> Dự đoán 1 (Có mua)\n"
            f"  Nếu P(1) <  0.5 (tức z <  0) -> Dự đoán 0 (Không mua)\n\n"
            f"Kết quả trên tập Validation:\n"
            f"  Val Loss     : {vb['val_loss']:.4f}\n"
            f"  Val Accuracy : {vb['val_acc']:.2f}%\n"
            f"  Dự đoán đúng : {n_ok}/{len(y_va)} mẫu\n"
            f"  Khoảng z_val : [{z_va.min():.2f}, {z_va.max():.2f}]"
        )
        self._make_step_layout(fig, "Bước 3: Hàm Sigmoid trên Validation", info)

    # Bước 4..6: Chi tiết tính z và Sigmoid cho 3 mẫu Validation
    def _render_val_sample_step(self, demo_idx: int):
        vb = self.val_bundle
        tr = vb["demo_traces"][demo_idx]
        feats = vb["features"]
        contribs = tr["contribs"]
        ok = tr["pred"] == tr["actual"]

        fig = Figure(figsize=(7.6, 5.4), dpi=100)
        ax1 = fig.add_subplot(211)
        ax2 = fig.add_subplot(212)

        # Biểu đồ trên: đóng góp w_j * x_j của từng đặc trưng + bias b
        labels = list(feats) + ["bias (b)"]
        vals = list(contribs) + [vb["b"]]
        cols = ["#16a34a" if v >= 0 else "#dc2626" for v in vals]
        ax1.barh(labels, vals, color=cols)
        ax1.axvline(0, color="#334155", linewidth=1)
        ax1.set_title(
            f"Mẫu Val #{tr['val_idx'] + 1}: Tổng z = {tr['z']:.3f} -> P(1) = {tr['prob_1']*100:.1f}% ({'Đúng' if ok else 'Sai'})",
            fontsize=10,
            fontweight="bold",
            color="#15803d" if ok else "#b91c1c",
        )
        ax1.set_xlabel("Đóng góp vào z (w_j * x_j)")
        ax1.tick_params(axis="y", labelsize=8)
        ax1.grid(axis="x", alpha=0.25)

        # Biểu đồ dưới: đặt điểm mẫu lên đường cong Sigmoid
        z_lim = max(5.0, abs(tr["z"]) + 1.5)
        z_grid = np.linspace(-z_lim, z_lim, 200)
        ax2.plot(z_grid, lrm.sigmoid(z_grid), color="#334155", linewidth=2)
        ax2.axhline(0.5, color="#dc2626", linestyle="--", linewidth=1.1)
        ax2.scatter([tr["z"]], [tr["prob_1"]], s=180, marker="*", color="#dc2626", zorder=5, label=f"Val #{tr['val_idx'] + 1} (z={tr['z']:.2f})")
        ax2.set_xlabel("z")
        ax2.set_ylabel("P(1)")
        ax2.legend(fontsize=8.5)
        ax2.grid(alpha=0.25)
        fig.tight_layout()

        lines = [
            f"Mẫu Validation #{tr['val_idx'] + 1}\n",
            "Chi tiết z = sum(w_j * x_j) + b:",
        ]
        for fname, xv, wv, cv in zip(feats, tr["x"], vb["w"], contribs):
            lines.append(f"  {fname:<18s}: {xv: .2f} * {wv: .2f} = {cv: .3f}")
        lines.extend([
            f"  {'bias (b)':<18s}: {vb['b']: .3f}",
            f"\nTổng z   = {tr['z']:.4f}",
            f"P(1)     = sigmoid({tr['z']:.4f}) = {tr['prob_1']:.4f} ({tr['prob_1']*100:.1f}%)",
            f"Dự đoán  : {lrm.CLASS_NAMES[tr['pred']]}",
            f"Thực tế  : {lrm.CLASS_NAMES[tr['actual']]}",
            f"Kết quả  : {'Đúng' if ok else 'Sai'}",
        ])
        self._make_step_layout(fig, f"Bước {demo_idx + 4}: Xem thử mẫu Val #{tr['val_idx'] + 1}", "\n".join(lines))

    # Bước 7: Đánh giá trên tập Test đúng 1 lần duy nhất
    def _render_final_test_step(self):
        vb = self.val_bundle
        _, y_test = vb["data"]["test"]
        te = lrm.evaluate_test_once(vb)
        match_mode = vb["mode"] if vb["mode"] != "sklearn" else "minibatch"
        match_bs = vb.get("batch_size", lre.BATCH_SIZE if match_mode == "minibatch" else 0)
        match_pat = vb.get("patience", lre.PATIENCE if match_mode == "minibatch" else 0)
        match_rate = lrm.get_match_rate(
            vb["dataset_key"], vb["learning_rate"], vb["epochs"],
            mode=match_mode, batch_size=match_bs, patience=match_pat,
        )
        self._clear_body()

        cards = tk.Frame(self.body, bg="#f8fafc")
        cards.pack(fill="x", pady=(0, 10))
        for i in range(4):
            cards.columnconfigure(i, weight=1)

        match_val = f"{match_rate:.2f}%" if match_rate is not None else "Chưa chạy bản kia"
        other = "sklearn" if vb["mode"] != "sklearn" else "Mini-batch"
        if vb["mode"] == "minibatch":
            sub_val = f"Best={vb['best_epoch']} / Stop={vb['epochs_run']} (BS={vb['batch_size']})"
        elif vb["mode"] == "manual":
            sub_val = f"Best Epoch = {vb['best_epoch']}, Loss = {vb['val_loss']:.4f}"
        else:
            sub_val = f"L-BFGS {vb['iterations']} vòng, Loss = {vb['val_loss']:.4f}"
        kpis = [
            ("Val Accuracy", f"{vb['val_acc']:.2f}%", sub_val, "#2563eb"),
            ("Test Accuracy", f"{te['test_acc']:.2f}%", f"Đúng {int((te['pred_test'] == y_test).sum())}/{len(y_test)} mẫu | Loss {te['test_loss']:.4f}", "#16a34a"),
            ("F1-Score (lớp 1)", f"{te['f1']:.2f}%", f"Precision {te['precision']:.1f}% | Recall {te['recall']:.1f}%", "#7c3aed"),
            (f"Khớp với {other}", match_val, f"Test: {te['test_ms']:.1f} ms | Train: {vb['train_ms']:.1f} ms", "#0f766e"),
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
        tab4 = tk.Frame(nb, bg="white")
        tab5 = tk.Frame(nb, bg="white")
        nb.add(tab1, text="  Biểu đồ & Confusion Matrix  ")
        nb.add(tab2, text="  Báo cáo & 10 mẫu Test  ")
        nb.add(tab3, text="  Trọng số w, b  ")
        nb.add(tab4, text="  So sánh 3 phương pháp  ")
        nb.add(tab5, text="  So sánh 3 bộ dữ liệu  ")

        # Tab 1: Loss & Confusion Matrix
        fig = Figure(figsize=(11, 4.3), dpi=100)
        ax1 = fig.add_subplot(121)
        if vb["mode"] in ("manual", "minibatch"):
            h = vb["history"]
            ax1.plot(h[:, 0], h[:, 1], color="#2563eb", label="Train Loss")
            ax1.plot(h[:, 0], h[:, 2], color="#ea580c", label="Val Loss")
            ax1.scatter([vb["best_epoch"]], [vb["val_loss"]], s=180, marker="*", color="#dc2626", zorder=5, label=f"Best Epoch={vb['best_epoch']}")
            if vb["mode"] == "minibatch" and vb.get("early_stopped"):
                ax1.axvline(vb["epochs_run"], color="#7c3aed", linestyle=":", linewidth=1.6, label=f"Early Stop={vb['epochs_run']}")
            ax1.set_title(f"Loss theo Epoch ({vb['mode_name']})", fontsize=10.5, fontweight="bold")
            ax1.set_xlabel("Epoch")
            ax1.legend(fontsize=8.5)
        else:
            bars = ax1.bar(["Train", "Validation", "Test"], [vb["train_loss"], vb["val_loss"], te["test_loss"]], color=["#2563eb", "#ea580c", "#16a34a"], width=0.5)
            for bar in bars:
                hv = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2, hv + 0.01, f"{hv:.4f}", ha="center", fontsize=9)
            ax1.set_ylim(0, max(vb["train_loss"], vb["val_loss"], te["test_loss"]) * 1.22)
            ax1.set_title("Binary Cross-Entropy Loss", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Loss")
        ax1.grid(alpha=0.25)

        ax2 = fig.add_subplot(122)
        cm = te["cm"]
        im = ax2.imshow(cm, cmap="Blues")
        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(lrm.CLASS_NAMES)
        ax2.set_yticklabels(lrm.CLASS_NAMES)
        ax2.set_xlabel("Dự đoán")
        ax2.set_ylabel("Thực tế")
        ax2.set_title("Confusion Matrix - Test", fontsize=11, fontweight="bold")
        for r in range(2):
            for c_i in range(2):
                ax2.text(
                    c_i, r, str(cm[r, c_i]),
                    ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if cm[r, c_i] > cm.max() / 2 else "black",
                )
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=tab1)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=8)

        # Tab 2: Classification Report + 10 mẫu Test
        left2 = tk.Frame(tab2, bg="white", padx=12, pady=10)
        left2.pack(side="left", fill="both", expand=True)
        right2 = tk.Frame(tab2, bg="white", padx=12, pady=10)
        right2.pack(side="right", fill="both", expand=True)

        tk.Label(left2, text="Classification Report (Tập Test)", bg="white", fg="#0f172a", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))
        tn, fp, fn, tp = cm.ravel()
        rep_txt = tk.Text(left2, font=("Consolas", 9), bg="#f8fafc", fg="#0f172a", relief="flat", padx=10, pady=10)
        rep_txt.insert(
            "1.0",
            f"Mô hình : {vb['mode_name']}\n"
            f"Dữ liệu : {vb['dataset_label']} ({len(vb['features'])} đặc trưng)\n"
            f"TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}\n\n"
            f"{te['report']}",
        )
        rep_txt.configure(state="disabled")
        rep_txt.pack(fill="both", expand=True)

        tk.Label(right2, text="10 mẫu Test đầu tiên", bg="white", fg="#0f172a", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))
        cols10 = ["STT", "Thực tế", "Dự đoán", "P(Có mua)", "Khớp"]
        t10 = ttk.Treeview(right2, columns=cols10, show="headings", height=11)
        for c_name in cols10:
            t10.heading(c_name, text=c_name)
            t10.column(c_name, width=92, anchor="center")
        for i in range(min(10, len(y_test))):
            act = int(y_test[i])
            prd = int(te["pred_test"][i])
            prb = float(te["prob_test"][i])
            t10.insert("", "end", values=[i + 1, lrm.CLASS_NAMES[act], lrm.CLASS_NAMES[prd], f"{prb * 100:.1f}%", "Đúng" if act == prd else "Sai"])
        t10.pack(fill="both", expand=True)

        # Tab 3: Bảng trọng số w, b
        self._build_weights_tab(tab3)

        # Tab 4: So sánh Full-batch vs Mini-batch + ES vs Sklearn
        self._build_method_compare_tab(tab4)

        # Tab 5: So sánh 3 bộ dữ liệu
        self._build_compare_tab(tab5)

    def _build_weights_tab(self, parent):
        vb = self.val_bundle
        lr_k = round(float(vb["learning_rate"]), 6)
        ep_k = int(vb["epochs"])
        ds_k = vb["dataset_key"]

        man_vb = self.val_cache.get(("manual", ds_k, lr_k, ep_k))
        mb_vb = self.val_cache.get(("minibatch", ds_k, lr_k, ep_k))
        sk_vb = self.val_cache.get(("sklearn", ds_k, lr_k, ep_k))

        cols = ["Đặc trưng", "Full-batch", "Mini-batch + ES", "Sklearn"]
        tv = ttk.Treeview(parent, columns=cols, show="headings")
        for c_name in cols:
            tv.heading(c_name, text=c_name)
            tv.column(c_name, width=210 if c_name == "Đặc trưng" else 145, anchor="w" if c_name == "Đặc trưng" else "center")

        for i, fname in enumerate(vb["features"]):
            tv.insert("", "end", values=[
                fname,
                f"{man_vb['w'][i]:.6f}" if man_vb is not None else "—",
                f"{mb_vb['w'][i]:.6f}" if mb_vb is not None else "—",
                f"{sk_vb['w'][i]:.6f}" if sk_vb is not None else "—",
            ])
        tv.insert("", "end", values=[
            "bias (b)",
            f"{man_vb['b']:.6f}" if man_vb is not None else "—",
            f"{mb_vb['b']:.6f}" if mb_vb is not None else "—",
            f"{sk_vb['b']:.6f}" if sk_vb is not None else "—",
        ])
        tv.pack(fill="both", expand=True, padx=12, pady=10)

    def _build_method_compare_tab(self, parent):
        for w in parent.winfo_children():
            w.destroy()

        vb = self.val_bundle
        key = (vb["dataset_key"], round(float(vb["learning_rate"]), 6), int(vb["epochs"]))
        cmp_data = self.method_cmp_cache.get(key)

        if cmp_data is None:
            wrap = tk.Frame(parent, bg="white")
            wrap.place(relx=0.5, rely=0.45, anchor="center")
            tk.Label(
                wrap,
                text=(
                    f"So sánh Full-batch GD, Mini-batch + Early Stopping (BS={lre.BATCH_SIZE}, Patience={lre.PATIENCE}) "
                    f"và Sklearn trên bộ {vb['dataset_label']}."
                ),
                bg="white", fg="#475569", font=("Segoe UI", 10),
            ).pack(pady=(0, 10))
            tk.Button(
                wrap,
                text="Chạy so sánh 3 phương pháp",
                command=lambda: self._load_method_compare(parent, key),
                bg="#2563eb", fg="white", relief="flat",
                padx=14, pady=8, font=("Segoe UI", 9, "bold"), cursor="hand2",
            ).pack()
            return

        df_m = cmp_data["df"]
        v_fb, v_mb = cmp_data["v_fb"], cmp_data["v_mb"]

        top_m = tk.Frame(parent, bg="white", padx=12, pady=6)
        top_m.pack(fill="x")
        cols_m = list(df_m.columns)
        tm = ttk.Treeview(top_m, columns=cols_m, show="headings", height=3)
        for c_name in cols_m:
            tm.heading(c_name, text=c_name)
            tm.column(c_name, width=165 if c_name == "Phương pháp" else 92, anchor="center")
        for row in df_m.itertuples(index=False):
            tm.insert("", "end", values=list(row))
        tm.pack(fill="x")

        fig_m = Figure(figsize=(10.5, 3.1), dpi=100)
        ax1 = fig_m.add_subplot(121)
        h_fb, h_mb = v_fb["history"], v_mb["history"]
        ax1.plot(h_fb[:, 0], h_fb[:, 2], color="#2563eb", linewidth=1.8, label=f"Full-batch (Best={v_fb['best_epoch']})")
        ax1.plot(h_mb[:, 0], h_mb[:, 2], color="#16a34a", linewidth=2.0, label=f"Mini-batch+ES (Best={v_mb['best_epoch']}, Stop={v_mb['epochs_run']})")
        ax1.scatter([v_fb["best_epoch"]], [v_fb["val_loss"]], color="#2563eb", s=60, zorder=5)
        ax1.scatter([v_mb["best_epoch"]], [v_mb["val_loss"]], color="#16a34a", s=80, marker="*", zorder=6)
        ax1.set_title("Tốc độ hội tụ Validation Loss", fontsize=10, fontweight="bold")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Validation Loss")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.25)

        ax2 = fig_m.add_subplot(122)
        x = np.arange(len(df_m))
        w = 0.25
        for offset, col_name, color in [
            (-w, "Val Acc (%)", "#60a5fa"),
            (0, "Test Acc (%)", "#2563eb"),
            (w, "F1 (%)", "#16a34a"),
        ]:
            bars = ax2.bar(x + offset, df_m[col_name], width=w, label=col_name, color=color)
            for bar in bars:
                hv = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.8, f"{hv:.1f}", ha="center", fontsize=7.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(["Full-batch", "Mini-batch + ES", "Sklearn"], fontsize=8.5, fontweight="bold")
        ax2.set_ylim(max(0, df_m["F1 (%)"].min() - 12), 104)
        ax2.set_ylabel("Tỷ lệ (%)")
        ax2.set_title("So sánh Val Acc, Test Acc và F1-Score", fontsize=10, fontweight="bold")
        ax2.legend(fontsize=8, loc="upper right", ncol=3, frameon=False)
        ax2.grid(axis="y", alpha=0.25)

        fig_m.tight_layout()
        canvas_m = FigureCanvasTkAgg(fig_m, master=parent)
        canvas_m.draw()
        canvas_m.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=(0, 8))

    def _load_method_compare(self, parent, key):
        ds_k, lr_k, ep_k = key
        data, feats = lrm.load_data(DATA_DIR, lrm.DATASETS[ds_k][1])

        v_fb = self.val_cache.get(("manual", ds_k, lr_k, ep_k))
        if v_fb is None:
            v_fb = lrm.fit_and_validate_manual(data, feats, ds_k, learning_rate=lr_k, epochs=ep_k, n_demo=3)
            self.val_cache[("manual", ds_k, lr_k, ep_k)] = v_fb
        t_fb = lrm.evaluate_test_once(v_fb)

        v_mb = self.val_cache.get(("minibatch", ds_k, lr_k, ep_k))
        if v_mb is None:
            v_mb = lre.fit_and_validate_minibatch(
                data, feats, ds_k, learning_rate=lr_k, epochs=ep_k,
                batch_size=lre.BATCH_SIZE, patience=lre.PATIENCE, seed=lre.SEED, n_demo=3,
            )
            self.val_cache[("minibatch", ds_k, lr_k, ep_k)] = v_mb
        t_mb = lrm.evaluate_test_once(v_mb)

        v_sk = self.val_cache.get(("sklearn", ds_k, lr_k, ep_k))
        if v_sk is None:
            v_sk = lrs.fit_and_validate_sklearn(data, feats, ds_k, learning_rate=lr_k, epochs=ep_k, n_demo=3)
            self.val_cache[("sklearn", ds_k, lr_k, ep_k)] = v_sk
        t_sk = lrm.evaluate_test_once(v_sk)

        m_fb = float(np.mean(t_fb["pred_test"] == t_sk["pred_test"]) * 100)
        m_mb = float(np.mean(t_mb["pred_test"] == t_sk["pred_test"]) * 100)

        df_m = pd.DataFrame([
            {
                "Phương pháp": "Full-batch GD",
                "Epoch chạy": ep_k,
                "Best Epoch": v_fb["best_epoch"],
                "Cập nhật": ep_k,
                "Val Loss": round(v_fb["val_loss"], 4),
                "Val Acc (%)": round(v_fb["val_acc"], 2),
                "Test Acc (%)": round(t_fb["test_acc"], 2),
                "F1 (%)": round(t_fb["f1"], 2),
                "Khớp SK (%)": round(m_fb, 2),
            },
            {
                "Phương pháp": "Mini-batch + ES",
                "Epoch chạy": v_mb["epochs_run"],
                "Best Epoch": v_mb["best_epoch"],
                "Cập nhật": v_mb["updates"],
                "Val Loss": round(v_mb["val_loss"], 4),
                "Val Acc (%)": round(v_mb["val_acc"], 2),
                "Test Acc (%)": round(t_mb["test_acc"], 2),
                "F1 (%)": round(t_mb["f1"], 2),
                "Khớp SK (%)": round(m_mb, 2),
            },
            {
                "Phương pháp": "Sklearn (L-BFGS)",
                "Epoch chạy": v_sk["iterations"],
                "Best Epoch": v_sk["iterations"],
                "Cập nhật": v_sk["iterations"],
                "Val Loss": round(v_sk["val_loss"], 4),
                "Val Acc (%)": round(v_sk["val_acc"], 2),
                "Test Acc (%)": round(t_sk["test_acc"], 2),
                "F1 (%)": round(t_sk["f1"], 2),
                "Khớp SK (%)": 100.0,
            },
        ])
        self.method_cmp_cache[key] = {"df": df_m, "v_fb": v_fb, "v_mb": v_mb, "v_sk": v_sk}
        self._build_method_compare_tab(parent)

    def _build_compare_tab(self, parent):
        for w in parent.winfo_children():
            w.destroy()

        if self.compare_df is None:
            wrap = tk.Frame(parent, bg="white")
            wrap.place(relx=0.5, rely=0.45, anchor="center")
            tk.Label(
                wrap,
                text="Bấm nút bên dưới để so sánh Logistic Regression trên 3 bộ dữ liệu (FE, Gốc, PCA).",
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
        top4 = tk.Frame(parent, bg="white", padx=12, pady=8)
        top4.pack(fill="x")
        cols_c = list(df_c.columns)
        tc = ttk.Treeview(top4, columns=cols_c, show="headings", height=4)
        for c_name in cols_c:
            tc.heading(c_name, text=c_name)
            tc.column(c_name, width=190 if c_name == "Bộ dữ liệu" else 110, anchor="center")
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
                hv = bar.get_height()
                ax_c.text(bar.get_x() + bar.get_width() / 2, hv + 1, f"{hv:.1f}%", ha="center", fontsize=8)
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
        lr, epochs = self._parse_params()
        rows = []
        for key, (label, suffix) in lrm.DATASETS.items():
            data, feats = lrm.load_data(DATA_DIR, suffix)
            vm = lrm.fit_and_validate_manual(data, feats, key, learning_rate=lr, epochs=epochs, n_demo=1)
            tm = lrm.evaluate_test_once(vm)
            vs = lrs.fit_and_validate_sklearn(data, feats, key, learning_rate=lr, epochs=epochs, n_demo=1)
            ts = lrm.evaluate_test_once(vs)
            match = float(np.mean(tm["pred_test"] == ts["pred_test"]) * 100)
            rows.append({
                "Bộ dữ liệu": label,
                "Số chiều": len(feats),
                "Best Epoch": vm["best_epoch"],
                "Val Acc (%)": round(vm["val_acc"], 2),
                "Tự cài Test Acc (%)": round(tm["test_acc"], 2),
                "Sklearn Test Acc (%)": round(ts["test_acc"], 2),
                "F1-Score (%)": round(tm["f1"], 2),
                "Khớp (%)": round(match, 2),
            })
        self.compare_df = pd.DataFrame(rows)
        self._build_compare_tab(parent)


if __name__ == "__main__":
    app = LogisticApp()
    app.mainloop()
