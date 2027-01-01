import sys
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rf_manual as rfm
import rf_sklearn as rfs

matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

STEP_LABELS = [
    "1. Train & Bootstrap",
    "2. Tính Gini & Cây",
    "3. Chọn K (Val)",
    "4. Val #1",
    "5. Val #2",
    "6. Val #3",
    "7. Kết quả Test",
]


def _short_name(name: str, max_len: int = 16) -> str:
    if len(name) <= max_len:
        return name
    return name[: max_len - 1] + "…"


def _format_num(val: float) -> str:
    if abs(val) >= 1000:
        return f"{val:,.0f}"
    if abs(val) >= 10:
        return f"{val:.1f}"
    return f"{val:.2f}"


def draw_decision_tree(
    ax,
    root: dict,
    title: str = "",
    highlight_ids=None,
):
    """Vẽ cây quyết định rõ ràng bằng Matplotlib với nhãn Gini / GiniGain / mẫu."""
    ax.clear()
    ax.set_axis_off()
    highlight_set = set(highlight_ids) if highlight_ids is not None else set()

    # Bước 1: tính tọa độ x theo thứ tự lá (in-order), y theo độ sâu
    leaf_x = [0.0]
    positions = {}
    max_depth = 0

    def assign_pos(node: dict, depth: int):
        nonlocal max_depth
        max_depth = max(max_depth, depth)
        nid = node["node_id"]
        if node["is_leaf"]:
            x = leaf_x[0]
            leaf_x[0] += 1.0
            positions[nid] = (x, depth)
            return x
        xl = assign_pos(node["left"], depth + 1)
        xr = assign_pos(node["right"], depth + 1)
        x = (xl + xr) / 2.0
        positions[nid] = (x, depth)
        return x

    assign_pos(root, 0)

    n_leaves = max(1, int(leaf_x[0]))
    x_pad = 0.65
    x_span = max(1.0, n_leaves - 1)
    y_step = 1.0

    # Chuẩn hóa kích thước hộp tùy số lượng lá và độ sâu
    box_w = min(0.86, max(0.46, 0.90 - 0.02 * max(0, n_leaves - 6)))
    box_h = min(0.56, max(0.38, 0.56 - 0.02 * max(0, max_depth - 3)))
    font_sz = 6.2 if n_leaves > 10 else (6.9 if n_leaves > 6 else 7.6)

    def to_xy(raw_x, depth):
        return raw_x, (max_depth - depth) * y_step

    # Bước 2: vẽ cạnh nối trước
    def draw_edges(node: dict):
        if node["is_leaf"]:
            return
        nid = node["node_id"]
        x0, y0 = to_xy(*positions[nid])
        for child, side_lbl, is_left in [
            (node["left"], "≤", True),
            (node["right"], ">", False),
        ]:
            cid = child["node_id"]
            x1, y1 = to_xy(*positions[cid])
            on_path = (nid in highlight_set) and (cid in highlight_set)
            color = "#dc2626" if on_path else "#64748b"
            lw = 2.4 if on_path else 1.15
            ax.plot([x0, x1], [y0 - box_h * 0.48, y1 + box_h * 0.48], color=color, linewidth=lw, zorder=1)
            mx = (x0 + x1) / 2.0 + (-0.09 if is_left else 0.09)
            my = (y0 + y1) / 2.0
            ax.text(
                mx, my, side_lbl,
                ha="center", va="center",
                fontsize=max(6.0, font_sz),
                fontweight="bold" if on_path else "normal",
                color=color,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
                zorder=2,
            )
            draw_edges(child)

    draw_edges(root)

    # Bước 3: vẽ các nút
    def draw_nodes(node: dict):
        nid = node["node_id"]
        x, y = to_xy(*positions[nid])
        on_path = nid in highlight_set
        pred = node["prediction"]
        c0, c1 = node["counts"]

        if node["is_leaf"]:
            fc = "#dbeafe" if pred == 0 else "#dcfce7"
            ec = "#dc2626" if on_path else ("#2563eb" if pred == 0 else "#16a34a")
            label = f"Lớp {pred} ({'KM' if pred == 0 else 'Mua'})\nG={node['gini']:.3f}\nn={node['n_samples']} [{c0},{c1}]"
        else:
            fc = "#eff6ff" if pred == 0 else "#f0fdf4"
            ec = "#dc2626" if on_path else "#334155"
            fname = _short_name(node["feature_name"], 13 if n_leaves > 8 else 16)
            thr = _format_num(node["threshold"])
            gain = node.get("gini_gain", 0.0)
            label = f"{fname} ≤ {thr}\nG={node['gini']:.2f} | Δ={gain:.3f}\nn={node['n_samples']} [{c0},{c1}]"

        if on_path:
            fc = "#fef3c7"

        patch = FancyBboxPatch(
            (x - box_w / 2.0, y - box_h / 2.0),
            box_w,
            box_h,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor=fc,
            edgecolor=ec,
            linewidth=2.3 if on_path else 1.15,
            zorder=3,
        )
        ax.add_patch(patch)
        ax.text(
            x, y, label,
            ha="center", va="center",
            fontsize=font_sz,
            color="#0f172a",
            fontweight="bold" if on_path else "normal",
            linespacing=1.22,
            zorder=4,
        )
        if not node["is_leaf"]:
            draw_nodes(node["left"])
            draw_nodes(node["right"])

    draw_nodes(root)

    ax.set_xlim(-x_pad, x_span + x_pad)
    ax.set_ylim(-0.65, max_depth * y_step + 0.65)
    if title:
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a", pad=8)


class RandomForestApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Random Forest - Dự đoán khách hàng mua hàng")
        self.geometry("1240x760")
        self.minsize(1020, 640)
        self.configure(bg="#f8fafc")

        self.dataset_map = {label: key for key, (label, _) in rfm.DATASETS.items()}
        self.dataset_var = tk.StringVar(value=rfm.DATASETS["fe"][0])
        self.m_var = tk.StringVar(value="3")
        self.depth_var = tk.StringVar(value=str(rfm.DEFAULT_MAX_DEPTH))

        self.val_cache = {}
        self.val_bundle = None
        self.compare_ds_df = None
        self.current_mode = None
        self.current_step = 0
        self.selected_tree_idx = 0
        self.val_view_choice = "Biểu quyết tổng hợp"
        self.is_playing = False
        self.after_id = None

        self.mode_btns = {}
        self.step_btns = []

        self._build_ui()
        self._sync_m_choices()
        self._show_welcome()

    def _build_ui(self):
        top = tk.Frame(self, bg="white", padx=16, pady=10)
        top.pack(fill="x")
        tk.Frame(self, bg="#e2e8f0", height=1).pack(fill="x")

        tk.Label(top, text="Random Forest", bg="white", fg="#0f172a", font=("Segoe UI", 14, "bold")).pack(side="left", padx=(0, 12))

        tk.Label(top, text="Dữ liệu:", bg="white", fg="#475569", font=("Segoe UI", 9)).pack(side="left")
        ds_cb = ttk.Combobox(
            top,
            textvariable=self.dataset_var,
            values=list(self.dataset_map.keys()),
            state="readonly",
            width=28,
            font=("Segoe UI", 9),
        )
        ds_cb.pack(side="left", padx=(5, 10))
        ds_cb.bind("<<ComboboxSelected>>", lambda _e: self._sync_m_choices())

        tk.Label(top, text="Thuộc tính m:", bg="white", fg="#475569", font=("Segoe UI", 9)).pack(side="left")
        self.m_cb = ttk.Combobox(
            top,
            textvariable=self.m_var,
            state="readonly",
            width=4,
            font=("Segoe UI", 9),
        )
        self.m_cb.pack(side="left", padx=(4, 10))

        tk.Label(top, text="Độ sâu:", bg="white", fg="#475569", font=("Segoe UI", 9)).pack(side="left")
        self.depth_cb = ttk.Combobox(
            top,
            textvariable=self.depth_var,
            values=["2", "3", "4", "5", "6", "8"],
            state="readonly",
            width=4,
            font=("Segoe UI", 9),
        )
        self.depth_cb.pack(side="left", padx=(4, 14))

        for mode_key, text in [
            ("manual", "RF tự cài (NumPy)"),
            ("sklearn", "RF thư viện (sklearn)"),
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
                padx=14,
                pady=6,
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
        self.btn_next.pack(side="left", padx=(4, 12))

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
                padx=9,
                pady=5,
                font=("Segoe UI", 9),
                cursor="hand2",
                state="disabled",
            )
            b.pack(side="left", padx=2)
            self.step_btns.append(b)

        self.body = tk.Frame(self, bg="#f8fafc", padx=16, pady=12)
        self.body.pack(fill="both", expand=True)

    def _sync_m_choices(self):
        ds_key = self.dataset_map[self.dataset_var.get()]
        data = rfm.load_dataset(ds_key)
        valid_m = [str(i) for i in range(1, data["n_features"])]
        self.m_cb.configure(values=valid_m)
        self.m_var.set(str(data["default_m"]))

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

        tk.Label(box, text="Random Forest - Dự đoán khả năng mua hàng", bg="white", fg="#0f172a", font=("Segoe UI", 13, "bold")).pack(anchor="w")
        msg = (
            "1. Chọn bộ dữ liệu (chưa scale để đọc ngưỡng cây dễ dàng), số thuộc tính m (< n) và độ sâu tối đa.\n"
            "2. Bấm RF tự cài (NumPy) hoặc RF thư viện (sklearn) để chạy.\n"
            "3. Xem trực quan bootstrap, bảng tính Gini & GiniGain, hình vẽ từng cây quyết định,\n"
            "   chọn K lẻ tốt nhất (3, 5, 7, 9) trên Validation và so sánh kết quả cuối trên Test."
        )
        tk.Label(box, text=msg, bg="white", fg="#334155", font=("Segoe UI", 10), justify="left").pack(anchor="w", pady=(8, 0))

    def start_mode(self, mode_key: str):
        self._stop_timer()
        self.current_mode = mode_key
        for k, b in self.mode_btns.items():
            b.configure(bg="#2563eb" if k == mode_key else "#e2e8f0", fg="white" if k == mode_key else "#0f172a")

        ds_key = self.dataset_map[self.dataset_var.get()]
        m_val = int(self.m_var.get())
        depth_val = int(self.depth_var.get())
        cache_key = (mode_key, ds_key, m_val, depth_val)
        if cache_key not in self.val_cache:
            if mode_key == "manual":
                self.val_cache[cache_key] = rfm.fit_and_validate_manual(
                    ds_key, max_features=m_val, max_depth=depth_val, n_demo=3
                )
            else:
                self.val_cache[cache_key] = rfs.fit_and_validate_sklearn(
                    ds_key, max_features=m_val, max_depth=depth_val, n_demo=3
                )
        self.val_bundle = self.val_cache[cache_key]
        self.selected_tree_idx = 0
        self.val_view_choice = "Biểu quyết tổng hợp"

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
            self.after_id = self.after(1800, lambda: self.go_to_step(self.current_step + 1, pause=False))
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
            self._render_bootstrap_step()
        elif step_idx == 1:
            self._render_tree_step()
        elif step_idx == 2:
            self._render_val_k_step()
        elif 3 <= step_idx <= 5:
            self._render_val_sample_step(step_idx - 3)
        else:
            self._render_final_test_step()

        if self.is_playing:
            self._schedule_next()

    def _make_step_layout(self, fig: Figure, step_title: str, info_text: str, controls_builder=None, right_width: int = 385):
        self._clear_body()

        left = tk.Frame(self.body, bg="white", highlightbackground="#e2e8f0", highlightthickness=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        if controls_builder is not None:
            ctrl = tk.Frame(left, bg="#f8fafc", padx=12, pady=7)
            ctrl.pack(fill="x")
            tk.Frame(left, bg="#e2e8f0", height=1).pack(fill="x")
            controls_builder(ctrl)

        canvas = FigureCanvasTkAgg(fig, master=left)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)

        right = tk.Frame(self.body, bg="white", width=right_width, highlightbackground="#e2e8f0", highlightthickness=1)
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

    # ==================== BƯỚC 1: TRAIN & BOOTSTRAP ====================

    def _render_bootstrap_step(self):
        vb = self.val_bundle
        data = vb["data"]
        y_tr = data["y_train"]
        trees = vb["trees_info"]
        n_trees = len(trees)

        fig = Figure(figsize=(7.6, 5.4), dpi=100)
        ax1 = fig.add_subplot(211)
        ax2 = fig.add_subplot(212)

        if vb["mode"] == "manual":
            tree_lbls = [f"Cây {i + 1}" for i in range(n_trees)]
            n_uniq = [t["bootstrap"]["n_unique"] for t in trees]
            n_dup = [t["bootstrap"]["n_duplicates"] for t in trees]
            n_oob = [t["bootstrap"]["n_oob"] for t in trees]
            x = np.arange(n_trees)
            w = 0.27
            b1 = ax1.bar(x - w, n_uniq, w, label="Mẫu duy nhất (In-bag)", color="#2563eb")
            b2 = ax1.bar(x, n_dup, w, label="Mẫu lặp lại (do hoàn lại)", color="#60a5fa")
            b3 = ax1.bar(x + w, n_oob, w, label="Ngoài túi (OOB)", color="#f59e0b")
            ax1.axhline(len(y_tr), color="#dc2626", linestyle="--", linewidth=1, label=f"Tổng N={len(y_tr)}")
            for bar in (b1, b2, b3):
                for rect in bar:
                    h = rect.get_height()
                    ax1.text(rect.get_x() + rect.get_width() / 2, h + 12, f"{int(h)}", ha="center", fontsize=6.5)
            ax1.set_xticks(x)
            ax1.set_xticklabels(tree_lbls)
            ax1.set_ylim(0, len(y_tr) * 1.18)
            ax1.set_ylabel("Số dòng")
            ax1.set_title("Bước 1A: Lấy mẫu Bootstrap cho từng cây (có hoàn lại)", fontsize=10.5, fontweight="bold")
            ax1.legend(fontsize=7.5, ncol=2, loc="upper right")
            ax1.grid(axis="y", alpha=0.25)

            # Ma trận chọn m thuộc tính trên n cột gốc
            mat = np.zeros((n_trees, data["n_features"]), dtype=int)
            for i, t in enumerate(trees):
                mat[i, t["feature_indices"]] = 1
            ax2.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=1.2)
            ax2.set_xticks(np.arange(data["n_features"]))
            ax2.set_xticklabels([_short_name(c, 10) for c in data["feature_cols"]], rotation=28, ha="right", fontsize=7.5)
            ax2.set_yticks(np.arange(n_trees))
            ax2.set_yticklabels(tree_lbls, fontsize=8)
            ax2.set_title(f"Bước 1B: Thuộc tính được dùng trong từng cây (chọn ngẫu nhiên m={vb['m_features']} tại mỗi nút)", fontsize=10, fontweight="bold")
            for i in range(n_trees):
                for j in range(data["n_features"]):
                    if mat[i, j] == 1:
                        ax2.text(j, i, "✓", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        else:
            c0, c1 = int((y_tr == 0).sum()), int((y_tr == 1).sum())
            bars = ax1.bar(["Không mua (0)", "Có mua (1)"], [c0, c1], color=["#3b82f6", "#22c55e"], width=0.5)
            for bar in bars:
                h = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{int(h)} ({h / len(y_tr) * 100:.1f}%)", ha="center", fontsize=9)
            ax1.set_ylim(0, max(c0, c1) * 1.2)
            ax1.set_ylabel("Số mẫu")
            ax1.set_title("Phân phối lớp tập Train (sklearn tự bootstrap nội bộ)", fontsize=10.5, fontweight="bold")
            ax1.grid(axis="y", alpha=0.25)

            mat = np.zeros((n_trees, data["n_features"]), dtype=int)
            for i, t in enumerate(trees):
                if len(t["feature_indices"]) > 0:
                    mat[i, t["feature_indices"]] = 1
            ax2.imshow(mat, cmap="Greens", aspect="auto", vmin=0, vmax=1.2)
            ax2.set_xticks(np.arange(data["n_features"]))
            ax2.set_xticklabels([_short_name(c, 10) for c in data["feature_cols"]], rotation=28, ha="right", fontsize=7.5)
            ax2.set_yticks(np.arange(n_trees))
            ax2.set_yticklabels([f"Cây {i + 1}" for i in range(n_trees)], fontsize=8)
            ax2.set_title(f"Thuộc tính xuất hiện trong các cây sklearn (max_features={vb['m_features']})", fontsize=10, fontweight="bold")
            for i in range(n_trees):
                for j in range(data["n_features"]):
                    if mat[i, j] == 1:
                        ax2.text(j, i, "✓", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

        fig.tight_layout(pad=1.6)

        lines = [
            f"Mô hình : {vb['mode_name']}",
            f"Dữ liệu : {data['label']}",
            f"Train   : {len(y_tr)} mẫu | Val: {len(data['y_val'])} | Test: {len(data['y_test'])}",
            f"Cột gốc : n = {data['n_features']} | Mỗi nút chọn ngẫu nhiên m = {vb['m_features']}",
            f"Độ sâu  : max_depth = {vb['max_depth']} | Seed = {vb['random_state']}",
            f"K thử   : {rfm.K_LIST} (số lẻ từ 3 đến 9)",
            f"T.gian  : train = {vb['train_ms']:.1f} ms",
            "",
            "--- Chi tiết từng cây ---",
        ]
        for t in trees:
            idx = t["tree_idx"] + 1
            mark = " [TRONG BEST K]" if idx <= vb["best_k"] else ""
            lines.append(f"\nCây {idx}{mark}:")
            if t["bootstrap"] is not None:
                b = t["bootstrap"]
                bc = t["boot_counts"]
                lines.append(f"  Bootstrap: {b['n_unique']} duy nhất, {b['n_duplicates']} lặp, {b['n_oob']} OOB")
                lines.append(f"  Nhãn [0,1]: {bc}")
            lines.append(f"  Cột đã dùng: {', '.join(t['feature_names'])}")
            lines.append(f"  Nút: {t['n_nodes']} | Lá: {t['n_leaves']} | Sâu thực: {t['actual_depth']}")

        self._make_step_layout(fig, "Bước 1: Bootstrap & chọn m thuộc tính", "\n".join(lines))

    # ==================== BƯỚC 2: TÍNH GINI & HIỂN THỊ CÂY ====================

    def _render_tree_step(self):
        vb = self.val_bundle
        trees = vb["trees_info"]
        idx = max(0, min(self.selected_tree_idx, len(trees) - 1))
        self.selected_tree_idx = idx
        t = trees[idx]
        root = t["root"]

        fig = Figure(figsize=(8.2, 5.4), dpi=100)
        ax = fig.add_subplot(111)
        in_best = "trong Best K" if (idx + 1) <= vb["best_k"] else "ngoài Best K"
        draw_decision_tree(
            ax,
            root,
            title=f"Cây #{idx + 1} ({in_best}) — {t['n_nodes']} nút, {t['n_leaves']} lá, sâu {t['actual_depth']}",
        )
        fig.tight_layout()

        def build_ctrl(parent):
            tk.Label(parent, text="Chọn cây để xem:", bg="#f8fafc", fg="#334155", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 8))
            for i in range(len(trees)):
                active = (i == idx)
                star = "*" if (i + 1) <= vb["best_k"] else ""
                tk.Button(
                    parent,
                    text=f"Cây {i + 1}{star}",
                    command=lambda ti=i: self._select_tree(ti),
                    bg="#2563eb" if active else ("#dbeafe" if (i + 1) <= vb["best_k"] else "white"),
                    fg="white" if active else "#0f172a",
                    relief="flat",
                    padx=8,
                    pady=3,
                    font=("Segoe UI", 8, "bold" if active else "normal"),
                    cursor="hand2",
                ).pack(side="left", padx=2)
            tk.Label(parent, text="  (* = thuộc Best K)", bg="#f8fafc", fg="#64748b", font=("Segoe UI", 8)).pack(side="left")

        lines = [
            f"CÂY QUYẾT ĐỊNH #{idx + 1} ({in_best})",
            f"Gini gốc : {root['gini']:.4f}",
            f"Số mẫu   : {root['n_samples']} (Lớp 0: {root['counts'][0]}, Lớp 1: {root['counts'][1]})",
            f"Cột dùng : {', '.join(t['feature_names'])}",
            "",
        ]
        if not root["is_leaf"]:
            lines.append("Phép chia TỐT NHẤT tại gốc:")
            lines.append(f"  {root['feature_name']} <= {root['threshold']:.4f}")
            lines.append(f"  Gini Trái  ({root['n_left']} mẫu): {root['gini_left']:.4f}")
            lines.append(f"  Gini Phải  ({root['n_right']} mẫu): {root['gini_right']:.4f}")
            lines.append(f"  GiniGain   = {root['gini_gain']:.4f}")
            lines.append("")

        cands = root.get("split_candidates")
        if cands:
            lines.append("Bảng tính GiniGain từng thuộc tính m tại gốc:")
            lines.append(f"{'Thuộc tính':<18} {'Ngưỡng':>9} {'Gain':>7}")
            lines.append("-" * 38)
            for c in cands:
                thr_s = f"{c['threshold']:.2f}" if c["threshold"] is not None else "—"
                lines.append(f"{_short_name(c['feature_name'], 17):<18} {thr_s:>9} {c['gini_gain']:>7.4f}")
        else:
            lines.append("Ghi chú: scikit-learn chọn ngẫu nhiên max_features tại mỗi nút tách; không xuất bảng ứng viên gốc.")

        lines.append("")
        lines.append("Chú thích màu trên hình:")
        lines.append("• Xanh dương: chiếm ưu thế Không mua (0)")
        lines.append("• Xanh lá   : chiếm ưu thế Có mua (1)")
        lines.append("• G = Gini  | Δ = GiniGain | [c0, c1] = đếm lớp")

        self._make_step_layout(fig, f"Bước 2: Gini & cấu trúc Cây #{idx + 1}", "\n".join(lines), controls_builder=build_ctrl, right_width=395)

    def _select_tree(self, tree_idx: int):
        self.is_playing = False
        self._stop_timer()
        self._update_play_btn()
        self.selected_tree_idx = tree_idx
        self._render_tree_step()

    # ==================== BƯỚC 3: CHỌN K LẺ TRÊN VALIDATION ====================

    def _render_val_k_step(self):
        vb = self.val_bundle
        df_t = vb["tuning_df"]

        fig = Figure(figsize=(7.6, 5.4), dpi=100)
        ax = fig.add_subplot(111)
        ax.plot(df_t["K"], df_t["Train Acc (%)"], marker="s", color="#94a3b8", linewidth=1.8, linestyle="--", label="Train Accuracy")
        ax.plot(df_t["K"], df_t["Val Acc (%)"], marker="o", color="#2563eb", linewidth=2.4, label="Validation Accuracy")
        ax.plot(df_t["K"], df_t["Val F1 (%)"], marker="^", color="#16a34a", linewidth=2.0, label="Validation F1-Score")
        ax.scatter([vb["best_k"]], [vb["val_acc"]], s=260, marker="*", color="#dc2626", zorder=5, label=f"Best K = {vb['best_k']} ({vb['val_acc']:.2f}%)")

        for row in df_t.itertuples(index=False):
            ax.text(row[0], row[2] + 0.6, f"{row[2]:.2f}%", ha="center", fontsize=8.5, fontweight="bold", color="#1e40af")

        ax.set_title(f"Chọn số cây K lẻ (3..9) trên Validation ({vb['mode_name']})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Số cây K (lẻ)")
        ax.set_ylabel("Tỷ lệ (%)")
        ax.set_xticks(rfm.K_LIST)
        ymin = max(0, min(df_t["Val F1 (%)"].min(), df_t["Val Acc (%)"].min()) - 6)
        ymax = min(102, max(df_t["Train Acc (%)"].max(), df_t["Val Acc (%)"].max()) + 6)
        ax.set_ylim(ymin, ymax)
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.25)
        fig.tight_layout()

        lines = [
            f"Tập Validation: {len(vb['data']['y_val'])} mẫu",
            f"Tham số: m={vb['m_features']}/{vb['data']['n_features']}, max_depth={vb['max_depth']}",
            "",
            "Kết quả theo số cây K lẻ (3 đến 9):",
            f"{'K':>3} | {'Train%':>7} | {'Val%':>7} | {'F1%':>7}",
            "-" * 34,
        ]
        for row in df_t.itertuples(index=False):
            mark = " <-- BEST" if row[0] == vb["best_k"] else ""
            lines.append(f"{row[0]:>3} | {row[1]:>6.2f}% | {row[2]:>6.2f}% | {row[3]:>6.2f}%{mark}")

        lines.extend([
            "",
            f"Chọn K tốt nhất: K = {vb['best_k']}",
            f"Val Accuracy   : {vb['val_acc']:.2f}%",
            f"Thời gian Val  : {vb['val_ms']:.1f} ms",
            "",
            "Lý do chọn K lẻ (3, 5, 7, 9):",
            "Với bài toán nhị phân (0/1), bỏ phiếu đa số qua số cây lẻ đảm bảo KHÔNG bao giờ bị hòa phiếu.",
        ])
        self._make_step_layout(fig, "Bước 3: Chọn K lẻ tốt nhất trên Val", "\n".join(lines))

    # ==================== BƯỚC 4..6: TRACE MẪU VAL ====================

    def _render_val_sample_step(self, demo_idx: int):
        vb = self.val_bundle
        tr = vb["demo_traces"][demo_idx]
        best_k = vb["best_k"]
        ok = tr["pred"] == tr["actual"]

        view_options = ["Biểu quyết tổng hợp"] + [f"Đường đi Cây {i + 1}" for i in range(best_k)]
        if self.val_view_choice not in view_options:
            self.val_view_choice = view_options[0]

        fig = Figure(figsize=(8.0, 5.4), dpi=100)
        ax = fig.add_subplot(111)

        if self.val_view_choice == "Biểu quyết tổng hợp":
            tree_labels = [f"Cây {i + 1}" for i in range(best_k)]
            preds = [tt["pred"] for tt in tr["tree_traces"]]
            probs = [tt["prob_leaf"] * 100 for tt in tr["tree_traces"]]
            colors = ["#2563eb" if p == 0 else "#16a34a" for p in preds]
            bars = ax.bar(tree_labels, probs, color=colors, width=0.58)
            ax.axhline(50, color="#dc2626", linestyle="--", linewidth=1.2, label="Ngưỡng 50% (Có mua)")
            for bar, p in zip(bars, preds):
                h = bar.get_height()
                lbl = "Phiếu 1\n(Mua)" if p == 1 else "Phiếu 0\n(KM)"
                ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, lbl, ha="center", va="bottom", fontsize=8, fontweight="bold")
            ax.set_ylim(0, 122)
            ax.set_ylabel("Xác suất P(Có mua) tại lá (%)")
            ax.set_title(
                f"Val #{tr['val_idx'] + 1} | Biểu quyết {best_k} cây: {tr['votes_0']} (KM) vs {tr['votes_1']} (Mua) → "
                f"{'ĐÚNG' if ok else 'SAI'}",
                fontsize=10.5,
                fontweight="bold",
                color="#15803d" if ok else "#b91c1c",
            )
            ax.legend(fontsize=8.5)
            ax.grid(axis="y", alpha=0.25)
        else:
            t_idx = int(self.val_view_choice.split()[-1]) - 1
            tt = tr["tree_traces"][t_idx]
            if vb["mode"] == "manual":
                root = vb["trees_info"][t_idx]["root"]
            else:
                root = tr["best_tree_roots"][t_idx]
            draw_decision_tree(
                ax,
                root,
                title=f"Val #{tr['val_idx'] + 1} trên Cây {t_idx + 1} — Dự đoán lớp {tt['pred']} (P1={tt['prob_leaf']*100:.1f}%)",
                highlight_ids=tt["path_ids"],
            )

        fig.tight_layout()

        def build_ctrl(parent):
            tk.Label(parent, text="Chế độ xem:", bg="#f8fafc", fg="#334155", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 8))
            var = tk.StringVar(value=self.val_view_choice)
            cb = ttk.Combobox(parent, textvariable=var, values=view_options, state="readonly", width=22, font=("Segoe UI", 9))
            cb.pack(side="left")

            def on_change(_e):
                self.is_playing = False
                self._stop_timer()
                self._update_play_btn()
                self.val_view_choice = var.get()
                self._render_val_sample_step(demo_idx)

            cb.bind("<<ComboboxSelected>>", on_change)
            tk.Label(parent, text="  (Chọn cây để xem đường đi màu đỏ/vàng)", bg="#f8fafc", fg="#64748b", font=("Segoe UI", 8)).pack(side="left")

        lines = [
            f"MẪU VALIDATION #{tr['val_idx'] + 1} (K = {best_k} cây)",
            f"Thực tế  : {rfm.CLASS_NAMES[tr['actual']]}",
            f"Dự đoán  : {rfm.CLASS_NAMES[tr['pred']]} ({'ĐÚNG' if ok else 'SAI'})",
            f"Phiếu    : Lớp 0 = {tr['votes_0']} | Lớp 1 = {tr['votes_1']}",
            f"Tỷ lệ 1  : {tr['prob_1'] * 100:.1f}%",
            "",
            "Giá trị đặc trưng của mẫu:",
        ]
        for fname, fval in tr["features"].items():
            lines.append(f"  {fname:<20}: {_format_num(fval)}")

        lines.append("")
        lines.append("Đường đi & lá trên từng cây:")
        for tt in tr["tree_traces"]:
            lines.append(f"\n• Cây {tt['tree_idx'] + 1} → Phiếu {tt['pred']} (P1={tt['prob_leaf']*100:.1f}%)")
            for r in tt["rules"]:
                lines.append(f"    {r}")

        self._make_step_layout(
            fig,
            f"Bước {demo_idx + 4}: Xem thử mẫu Val #{tr['val_idx'] + 1}",
            "\n".join(lines),
            controls_builder=build_ctrl,
            right_width=395,
        )

    # ==================== BƯỚC 7: KẾT QUẢ TEST & SO SÁNH ====================

    def _render_final_test_step(self):
        vb = self.val_bundle
        data = vb["data"]
        te = rfm.evaluate_test_once(vb)
        match_rate = rfm.get_match_rate(
            vb["dataset_key"], vb["m_features"], vb["max_depth"], vb["random_state"]
        )
        self._clear_body()

        cards = tk.Frame(self.body, bg="#f8fafc")
        cards.pack(fill="x", pady=(0, 10))
        for i in range(4):
            cards.columnconfigure(i, weight=1)

        match_val = f"{match_rate:.2f}%" if match_rate is not None else "Chưa chạy bản kia"
        other = "sklearn" if vb["mode"] == "manual" else "tự cài"
        kpis = [
            ("Val Accuracy", f"{vb['val_acc']:.2f}%", f"Best K = {vb['best_k']}, m = {vb['m_features']}/{data['n_features']}", "#2563eb"),
            ("Test Accuracy", f"{te['test_acc']:.2f}%", f"Đúng {int((te['pred_test'] == data['y_test']).sum())}/{len(data['y_test'])} mẫu", "#16a34a"),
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
        nb.add(tab1, text="  Biểu đồ & Confusion Matrix  ")
        nb.add(tab2, text="  So sánh Thủ công vs Sklearn  ")
        nb.add(tab3, text="  Báo cáo & 10 mẫu Test  ")
        nb.add(tab4, text="  So sánh 3 bộ dữ liệu  ")

        # Tab 1: Val vs K & Confusion Matrix
        fig = Figure(figsize=(11, 4.3), dpi=100)
        ax1 = fig.add_subplot(121)
        df_t = vb["tuning_df"]
        ax1.plot(df_t["K"], df_t["Train Acc (%)"], marker="s", linestyle="--", color="#94a3b8", label="Train")
        ax1.plot(df_t["K"], df_t["Val Acc (%)"], marker="o", color="#2563eb", linewidth=2.2, label="Validation")
        ax1.scatter([vb["best_k"]], [vb["val_acc"]], s=200, marker="*", color="#dc2626", zorder=5, label=f"Best K={vb['best_k']}")
        ax1.set_title("Accuracy theo số cây K lẻ (3..9)", fontsize=11, fontweight="bold")
        ax1.set_xlabel("K")
        ax1.set_ylabel("Accuracy (%)")
        ax1.set_xticks(rfm.K_LIST)
        ax1.legend(fontsize=8.5)
        ax1.grid(alpha=0.25)

        ax2 = fig.add_subplot(122)
        cm = te["cm"]
        im = ax2.imshow(cm, cmap="Blues")
        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(rfm.CLASS_NAMES)
        ax2.set_yticklabels(rfm.CLASS_NAMES)
        ax2.set_xlabel("Dự đoán")
        ax2.set_ylabel("Thực tế")
        ax2.set_title(f"Confusion Matrix - Test (K={vb['best_k']})", fontsize=11, fontweight="bold")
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

        # Tab 2: So sánh Thủ công vs Sklearn cùng tham số
        self._build_compare_lib_tab(tab2)

        # Tab 3: Classification Report + 10 mẫu test
        left3 = tk.Frame(tab3, bg="white", padx=12, pady=10)
        left3.pack(side="left", fill="both", expand=True)
        right3 = tk.Frame(tab3, bg="white", padx=12, pady=10)
        right3.pack(side="right", fill="both", expand=True)

        tk.Label(left3, text="Classification Report (Tập Test)", bg="white", fg="#0f172a", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))
        tn, fp, fn, tp = cm.ravel()
        rep_txt = tk.Text(left3, font=("Consolas", 9), bg="#f8fafc", fg="#0f172a", relief="flat", padx=10, pady=10)
        rep_txt.insert(
            "1.0",
            f"Mô hình : {vb['mode_name']}\n"
            f"Dữ liệu : {data['label']} (m={vb['m_features']}/{data['n_features']}, depth={vb['max_depth']}, K={vb['best_k']})\n"
            f"TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}\n\n"
            f"{te['report']}",
        )
        rep_txt.configure(state="disabled")
        rep_txt.pack(fill="both", expand=True)

        tk.Label(right3, text="10 mẫu Test đầu tiên", bg="white", fg="#0f172a", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))
        cols10 = ["STT", "Thực tế", "Dự đoán", "P(Có mua)", "Khớp"]
        t10 = ttk.Treeview(right3, columns=cols10, show="headings", height=11)
        for c_name in cols10:
            t10.heading(c_name, text=c_name)
            t10.column(c_name, width=92, anchor="center")
        for i in range(min(10, len(data["y_test"]))):
            act = int(data["y_test"][i])
            prd = int(te["pred_test"][i])
            prb = float(te["prob_test"][i])
            t10.insert("", "end", values=[i + 1, rfm.CLASS_NAMES[act], rfm.CLASS_NAMES[prd], f"{prb * 100:.1f}%", "Đúng" if act == prd else "Sai"])
        t10.pack(fill="both", expand=True)

        # Tab 4: So sánh 3 bộ dữ liệu
        self._build_compare_datasets_tab(tab4)

    def _build_compare_lib_tab(self, parent, force_run: bool = False):
        for w in parent.winfo_children():
            w.destroy()

        vb = self.val_bundle
        both_ready = (
            rfm.get_match_rate(
                vb["dataset_key"], vb["m_features"], vb["max_depth"], vb["random_state"]
            )
            is not None
        )

        if not both_ready and not force_run:
            wrap = tk.Frame(parent, bg="white")
            wrap.place(relx=0.5, rely=0.45, anchor="center")
            tk.Label(
                wrap,
                text="Bấm nút bên dưới để chạy đối chiếu bản Tự cài và Sklearn (mỗi bản chỉ Test đúng 1 lần).",
                bg="white", fg="#475569", font=("Segoe UI", 10),
            ).pack(pady=(0, 10))
            tk.Button(
                wrap,
                text="So sánh Thủ công vs Sklearn",
                command=lambda: self._build_compare_lib_tab(parent, force_run=True),
                bg="#2563eb", fg="white", relief="flat",
                padx=14, pady=8, font=("Segoe UI", 9, "bold"), cursor="hand2",
            ).pack()
            return

        cmp_res = rfs.compare_manual_vs_sklearn(
            vb["dataset_key"],
            max_features=vb["m_features"],
            max_depth=vb["max_depth"],
            random_state=vb["random_state"],
        )
        df_s = cmp_res["summary_df"]
        df_k = cmp_res["k_compare_df"]

        top_box = tk.Frame(parent, bg="white", padx=12, pady=8)
        top_box.pack(fill="x")
        cols = list(df_s.columns)
        tv = ttk.Treeview(top_box, columns=cols, show="headings", height=3)
        for c_name in cols:
            tv.heading(c_name, text=c_name)
            tv.column(c_name, width=130 if c_name == "Mô hình" else 88, anchor="center")
        for row in df_s.itertuples(index=False):
            tv.insert("", "end", values=list(row))
        tv.pack(fill="x")

        note = (
            f"Độ khớp dự đoán Test: {cmp_res['match_rate']:.2f}%  |  "
            f"Cả 2 bản đều chọn ngẫu nhiên m = {vb['m_features']} thuộc tính tại mỗi nút tách (chênh lệch nhỏ do khác RNG và Hard/Soft Voting)."
        )
        tk.Label(top_box, text=note, bg="white", fg="#334155", font=("Segoe UI", 9), justify="left").pack(anchor="w", pady=(6, 0))

        fig = Figure(figsize=(10.5, 3.0), dpi=100)
        ax1 = fig.add_subplot(121)
        ax1.plot(df_k["K"], df_k["Manual Val (%)"], marker="o", color="#2563eb", linewidth=2.2, label="Tự cài (NumPy)")
        ax1.plot(df_k["K"], df_k["Sklearn Val (%)"], marker="s", color="#ea580c", linewidth=2.2, label="Thư viện (sklearn)")
        ax1.set_title("Validation Accuracy theo K (cùng m, depth)", fontsize=10, fontweight="bold")
        ax1.set_xlabel("K")
        ax1.set_ylabel("Accuracy (%)")
        ax1.set_xticks(rfm.K_LIST)
        ax1.legend(fontsize=8.5)
        ax1.grid(alpha=0.25)

        ax2 = fig.add_subplot(122)
        metrics = ["Val Acc (%)", "Test Acc (%)", "Precision (%)", "Recall (%)", "F1 (%)"]
        x = np.arange(len(metrics))
        w = 0.34
        man_vals = [df_s.iloc[0][m] for m in metrics]
        sk_vals = [df_s.iloc[1][m] for m in metrics]
        b1 = ax2.bar(x - w / 2, man_vals, width=w, color="#2563eb", label="Tự cài (NumPy)")
        b2 = ax2.bar(x + w / 2, sk_vals, width=w, color="#ea580c", label="Thư viện (sklearn)")
        for b in (b1, b2):
            for rect in b:
                h = rect.get_height()
                ax2.text(rect.get_x() + rect.get_width() / 2, h + 1, f"{h:.1f}", ha="center", fontsize=7.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(["Val Acc", "Test Acc", "Precision", "Recall", "F1"])
        ax2.set_ylim(0, 108)
        ax2.set_title("So sánh chỉ số cuối cùng", fontsize=10, fontweight="bold")
        ax2.legend(fontsize=8.5)
        ax2.grid(axis="y", alpha=0.25)
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=(0, 8))

    def _build_compare_datasets_tab(self, parent):
        for w in parent.winfo_children():
            w.destroy()

        if self.compare_ds_df is None:
            wrap = tk.Frame(parent, bg="white")
            wrap.place(relx=0.5, rely=0.45, anchor="center")
            tk.Label(
                wrap,
                text="Bấm nút bên dưới để so sánh Random Forest (tự cài & sklearn) trên 3 bộ dữ liệu chưa scale.",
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

        df_c = self.compare_ds_df
        top3 = tk.Frame(parent, bg="white", padx=12, pady=8)
        top3.pack(fill="x")
        cols_c = list(df_c.columns)
        tc = ttk.Treeview(top3, columns=cols_c, show="headings", height=4)
        for c_name in cols_c:
            tc.heading(c_name, text=c_name)
            tc.column(c_name, width=185 if c_name == "Bộ dữ liệu" else 108, anchor="center")
        for row in df_c.itertuples(index=False):
            tc.insert("", "end", values=list(row))
        tc.pack(fill="x")

        fig_c = Figure(figsize=(10, 3.0), dpi=100)
        ax_c = fig_c.add_subplot(111)
        x = np.arange(len(df_c))
        w = 0.25
        for offset, col_name, color in [
            (-w, "Test Acc TC (%)", "#2563eb"),
            (0, "Test Acc SK (%)", "#ea580c"),
            (w, "F1 TC (%)", "#16a34a"),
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
        depth_val = int(self.depth_var.get())
        self.compare_ds_df = rfs.compare_all_datasets(max_depth=depth_val)
        self._build_compare_datasets_tab(parent)


if __name__ == "__main__":
    app = RandomForestApp()
    app.mainloop()
