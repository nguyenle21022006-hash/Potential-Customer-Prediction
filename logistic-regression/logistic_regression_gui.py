import argparse
import queue
import threading
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    confusion_matrix, f1_score,
    precision_score, recall_score,
)

# IMPORT THUẬT TOÁN
from logistic_regression_manual import train_manual, load_data
from logistic_regression_sklearn import train_library

DATA_DIR = Path(__file__).resolve().parent.parent / "dataset"
DATASETS = {
    "Feature Engineering + Scale": "fe_scaled",
    "Scaled (không FE)": "scaled",
    "PCA": "pca",
}
NAMES = {"manual": "Thủ công (NumPy)", "sklearn": "Thư viện (sklearn)"}
STEP_NAMES = [
    "1. Khởi tạo", "2. Sigmoid", "3. Tính Loss", "4. Đạo hàm",
    "5. Cập nhật w, b", "6. Validation Loss", "7. Kết quả Test",
]


def add_display_metrics(result):
    # TÍNH CÁC CHỈ SỐ ĐÁNH GIÁ
    for split in ("val", "test"):
        row = result[split]
        if split == "test":
            predictions = row["Kết quả dự đoán"]
            y = predictions["Nhãn thực tế"].to_numpy()
            pred = predictions["Nhãn dự đoán"].to_numpy()
        else:
            y, pred = row["actual"], row["predicted"]
        row.update(
            precision=float(precision_score(y, pred, zero_division=0)),
            recall=float(recall_score(y, pred, zero_division=0)),
            f1=float(f1_score(y, pred, zero_division=0)),
            cm=confusion_matrix(y, pred, labels=[0, 1]),
        )
    return result


def draw_charts(figure, result):
    figure.clear()
    ax_loss, ax_cm = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.65, 1]})
    figure.set_facecolor("#ffffff")
    if result["mode"] == "manual":
        h = result["history"]
        ax_loss.plot(h[:, 0], h[:, 1], color="#2455ae", lw=1.8, label="Loss Train (trước cập nhật)")
        ax_loss.plot(h[:, 0], h[:, 2], color="#d58a25", lw=1.8, label="Loss Validation (sau cập nhật)")
        e = result["selected_epoch"]
        ax_loss.scatter([e], [h[e - 1, 2]], color="#08866e", s=55, zorder=4)
        ax_loss.axvline(e, color="#08866e", ls="--", lw=1)
        ax_loss.set_title(f"Loss theo epoch — sử dụng epoch {e}")
        ax_loss.set_xlabel("Epoch")
        ax_loss.legend(loc="upper right", fontsize=8)
    else:
        labels = ["Train", "Validation", "Test"]
        vals = [result["train"]["loss"], result["val"]["loss"], result["test"]["Loss Test"]]
        bars = ax_loss.bar(labels, vals, color=["#2455ae", "#d58a25", "#08866e"], width=.58)
        ax_loss.bar_label(bars, fmt="%.4f", padding=3)
        ax_loss.set_ylim(0, max(vals) * 1.23)
        ax_loss.set_title(f"Loss sau fit — {result['iterations']} vòng L-BFGS")
        ax_loss.set_xlabel("Tập dữ liệu")
    ax_loss.set_ylabel("Binary Cross-Entropy")
    ax_loss.grid(axis="y", alpha=.2)

    cm = result["test"]["cm"]
    ax_cm.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center",
                       fontsize=17, fontweight="bold",
                       color="white" if cm[i, j] > cm.max() * .5 else "#16345c")
    ax_cm.set_xticks([0, 1], ["0 - Không mua", "1 - Mua"])
    ax_cm.set_yticks([0, 1], ["0 - Không mua", "1 - Mua"])
    ax_cm.set_xlabel("Nhãn dự đoán")
    ax_cm.set_ylabel("Nhãn thực tế")
    ax_cm.set_title("Confusion Matrix - Test")
    ax_cm.tick_params(axis="both", labelsize=8)
    figure.tight_layout(pad=2)


def detail_for(result, epoch, step):
    if result["mode"] == "sklearn":
        return [
            ("Khởi tạo mô hình", "LogisticRegression(C=∞, solver='lbfgs', max_iter=..., tol=1e-9)\nKhông dùng regularization."),
            ("Huấn luyện", f"model.fit(X_train, y_train)\nThư viện hoàn thành {result['iterations']} vòng tối ưu. Sklearn không trả lịch sử w, b theo epoch."),
            ("Tính xác suất", "model.predict_proba(X)[:, 1]\nXác suất của lớp mua hàng (1)."),
            ("Tính Loss", f"Loss Train: {result['train']['loss']:.6f}\nLoss Validation: {result['val']['loss']:.6f}\nlog_loss(y, p)"),
            ("Lấy tham số", "w = model.coef_[0]\nb = model.intercept_[0]\n" +
             "\n".join(f"{f}: {v:.6f}" for f,v in zip(result["features"], result["w"])) +
             f"\nBias: {result['b']:.6f}"),
            ("Kiểm định", f"Đánh giá Validation sau fit; không chọn epoch.\nAccuracy: {result['val']['accuracy']:.2%}"),
            ("Đánh giá Test", f"model.predict(X_test)\nĐúng {result['test']['Số mẫu dự đoán đúng']}/{result['test']['Tổng số mẫu kiểm tra']} mẫu\nAccuracy: {result['test']['Độ chính xác']:.2%}\nF1-score: {result['test']['f1']:.2%}"),
        ][step]
    epoch = max(1, min(epoch, result["epochs"]))
    tr = result["traces"][epoch - 1]
    def vector(label, vec):
        return label + "\n" + "\n".join(f"  {c:<24} {v: .6f}" for c,v in zip(result["features"],vec))
    if step == 0:
        return "Khởi tạo w và b (một lần)", f"w = np.zeros({len(result['features'])})\nb = 0.0\n\nLearning rate = {result['learning_rate']}\nEpoch tối đa = {result['epochs']}"
    if step == 1:
        return f"Epoch {epoch} — Tính xác suất", f"z = X_train @ w + b\ny_hat = 1 / (1 + exp(-z))\n\nMẫu đầu tiên của Train: y = {result['train_y0']}\nz = {tr['z0']:.6f}\ny_hat = {tr['p0']:.6f}\nBias trước cập nhật: {tr['old_b']:.6f}\n\n" + vector("w trước cập nhật:",tr["old_w"])
    if step == 2:
        return f"Epoch {epoch} — Loss Train", f"L = -mean(y*log(p) + (1-y)*log(1-p))\n\nLoss Train (trước cập nhật): {tr['loss']:.6f}"
    if step == 3:
        return f"Epoch {epoch} — Tính đạo hàm", "error = y_hat - y_train\ndw = X_train.T @ error / m\ndb = mean(error)\n\n" + vector("Gradient dw:",tr["dw"]) + f"\nGradient db: {tr['db']:.6f}"
    if step == 4:
        return f"Epoch {epoch} — Cập nhật w và b", f"w = w - learning_rate * dw\nb = b - learning_rate * db\n\nBias cũ: {tr['old_b']:.6f}\nBias mới: {tr['new_b']:.6f}\n\n" + vector("w sau cập nhật:",tr["new_w"])
    if step == 5:
        return f"Epoch {epoch} — Loss Validation", f"z_val = X_val @ w + b\ny_hat_val = sigmoid(z_val)\nval_loss = BCE(y_val, y_hat_val)\n\nDùng w, b từ bước 5.\nMẫu đầu tiên của Validation: y = {result['val_y0']}\nz_val = {tr['zv0']:.6f}\ny_hat_val = {tr['pv0']:.6f}\n\nLoss Validation: {tr['val_loss']:.6f}\nKhông cập nhật w, b từ Validation."
    return "Kết quả sau huấn luyện", f"Đã hoàn thành: {result['epochs']} epoch\nEpoch tốt nhất: {result['best_epoch']}\nLoss Validation thấp nhất: {result['best_val_loss']:.6f}\nEpoch dùng Test: {result['selected_epoch']}\n\nValidation Accuracy: {result['val']['accuracy']:.2%}\nLoss Test: {result['test']['Loss Test']:.6f}\nTest Accuracy: {result['test']['Độ chính xác']:.2%}\nDự đoán đúng: {result['test']['Số mẫu dự đoán đúng']}/{result['test']['Tổng số mẫu kiểm tra']}\n\n" + vector("Trọng số dùng để Test:",result["w"]) + f"\nBias: {result['b']:.6f}"


def start_gui(data_dir):
    import tkinter as tk
    from tkinter import messagebox, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    BG, WHITE, INK, MUTED = "#f1f5f9", "#ffffff", "#17263b", "#64748b"
    BLUE, GREEN, BORDER = "#2455ae", "#08866e", "#dbe4ef"
    root = tk.Tk()
    root.title("Logistic Regression | Dự đoán khách hàng mua hàng")
    root.geometry("1380x880")
    root.minsize(970, 680)
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=("Segoe UI", 10), background=BG, foreground=INK)
    style.configure("TFrame", background=BG)
    style.configure("TLabel", background=BG, foreground=INK)
    style.configure("TButton", padding=(12, 8))
    style.configure("Primary.TButton", background=BLUE, foreground=WHITE, borderwidth=0)
    style.map("Primary.TButton", background=[("disabled", "#94a3b8"), ("active", "#19468f")])
    style.configure("Compare.TButton", background=GREEN, foreground=WHITE, borderwidth=0)
    style.map("Compare.TButton", background=[("disabled", "#94a3b8"), ("active", "#06705b")])
    style.configure("TNotebook", background=BG, borderwidth=0)
    style.configure("TNotebook.Tab", padding=(16, 10), font=("Segoe UI", 10, "bold"))
    style.map("TNotebook.Tab", background=[("selected", WHITE)], foreground=[("selected", BLUE)])
    style.configure("Treeview", rowheight=27, background=WHITE, fieldbackground=WHITE, foreground=INK)
    style.configure("Treeview.Heading", background="#eaf0f8", foreground=INK, font=("Segoe UI", 10, "bold"))

    results, events = {}, queue.Queue()
    state = {"mode": "manual", "step": 0, "busy": False, "auto": False, "token": 0}
    available = [label for label, suffix in DATASETS.items()
                 if all((data_dir / f"{split}_{suffix}.csv").exists() for split in ("train","val","test"))]
    dataset_var = tk.StringVar(value=available[0] if available else "Feature Engineering + Scale")
    lr_var = tk.StringVar(value="0.1")
    epoch_var = tk.StringVar(value="1000")
    select_var = tk.StringVar(value="Loss Validation thấp nhất")
    view_var = tk.StringVar(value=NAMES["manual"])
    trace_epoch = tk.StringVar(value="1")
    filter_var = tk.StringVar(value="Tất cả")
    status = tk.StringVar(value="Chọn thuật toán để bắt đầu.")

    header = tk.Frame(root, bg="#172c50", padx=22, pady=13)
    header.pack(fill="x")
    tk.Label(header, text="Logistic Regression", font=("Segoe UI", 22, "bold"), fg=WHITE, bg="#172c50").pack(side="left")
    tk.Label(header, text="Dự đoán khách hàng mua hàng", font=("Segoe UI", 11), fg="#d9e6ff", bg="#172c50").pack(side="left", padx=18)

    toolbar = ttk.Frame(root, padding=(18,12))
    toolbar.pack(fill="x")
    def field(parent, text, widget, col):
        ttk.Label(parent, text=text).grid(row=0,column=col,sticky="w",padx=(0,12))
        widget.grid(row=1,column=col,sticky="ew",padx=(0,12),pady=(3,0))
    dataset = ttk.Combobox(toolbar, state="readonly", values=available or list(DATASETS), textvariable=dataset_var, width=28)
    field(toolbar, "Bộ dữ liệu", dataset, 0)
    lr = ttk.Entry(toolbar, width=9, textvariable=lr_var)
    field(toolbar, "Learning rate", lr, 1)
    ep = ttk.Entry(toolbar, width=9, textvariable=epoch_var)
    field(toolbar, "Epoch / max_iter", ep, 2)
    selection = ttk.Combobox(toolbar, state="readonly", values=["Loss Validation thấp nhất","Epoch cuối"], textvariable=select_var, width=25)
    field(toolbar, "Chọn w, b (chỉ thủ công)", selection, 3)

    buttons = ttk.Frame(toolbar)
    buttons.grid(row=0,column=4,rowspan=2,sticky="e",padx=(2,0))
    toolbar.columnconfigure(4,weight=1)
    action_buttons = [
        ttk.Button(buttons, text="Chạy thủ công", style="Primary.TButton", command=lambda: launch(["manual"])),
        ttk.Button(buttons, text="Chạy thư viện", style="Primary.TButton", command=lambda: launch(["sklearn"])),
        ttk.Button(buttons, text="So sánh cả hai", style="Compare.TButton", command=lambda: launch(["manual","sklearn"])),
    ]
    for btn in action_buttons: btn.pack(side="left",padx=(4,0))
    controls = [dataset,lr,ep,selection] + action_buttons

    statusbar = ttk.Frame(root,padding=(18,0,18,8))
    statusbar.pack(fill="x")
    ttk.Label(statusbar, textvariable=status).pack(side="left",fill="x",expand=True)
    progressbar = ttk.Progressbar(statusbar,length=190,maximum=100,mode="determinate")
    progressbar.pack(side="right")

    cards = ttk.Frame(root,padding=(18,2,18,10))
    cards.pack(fill="x")
    card_labels = []
    for i,(label,color) in enumerate([("Validation Accuracy",BLUE),("Test Accuracy",GREEN),("F1-score lớp 1","#7652b5")]):
        cards.columnconfigure(i,weight=1,uniform="cards")
        frame=tk.Frame(cards,bg=WHITE,highlightbackground=BORDER,highlightthickness=1,padx=14,pady=10)
        frame.grid(row=0,column=i,sticky="nsew",padx=(0 if i==0 else 5,0 if i==2 else 5))
        tk.Label(frame,text=label,font=("Segoe UI",10),bg=WHITE,fg=MUTED).pack(anchor="w")
        v=tk.Label(frame,text="—",font=("Segoe UI",22,"bold"),bg=WHITE,fg=color)
        v.pack(anchor="w",pady=(2,2))
        d=tk.Label(frame,text="Chưa huấn luyện",font=("Segoe UI",9),bg=WHITE,fg=MUTED)
        d.pack(anchor="w")
        card_labels.append((v,d))

    context=ttk.Frame(root,padding=(18,0,18,8))
    context.pack(fill="x")
    ttk.Label(context,text="Thuật toán:").pack(side="left")
    view=ttk.Combobox(context,textvariable=view_var,state="readonly",values=list(NAMES.values()),width=25)
    view.pack(side="left",padx=8)
    view.bind("<<ComboboxSelected>>",lambda _: change_view())
    context_note=tk.StringVar(value="Chưa huấn luyện.")
    ttk.Label(context,textvariable=context_note).pack(side="left",padx=8)

    nb=ttk.Notebook(root)
    nb.pack(fill="both",expand=True,padx=18,pady=(0,12))
    steps_tab=ttk.Frame(nb,padding=12)
    plots_tab=ttk.Frame(nb,padding=8)
    compare_tab=ttk.Frame(nb,padding=12)
    predict_tab=ttk.Frame(nb,padding=12)
    weights_tab=ttk.Frame(nb,padding=12)
    for tab,title in [(steps_tab,"Quy trình thuật toán"),(plots_tab,"Biểu đồ & Confusion Matrix"),(compare_tab,"So sánh thủ công / thư viện"),(predict_tab,"Kết quả dự đoán"),(weights_tab,"Trọng số và Bias")]:
        nb.add(tab,text=title)

    stepcontrols=ttk.Frame(steps_tab)
    stepcontrols.pack(fill="x",pady=(0,8))
    ttk.Button(stepcontrols,text="‹ Trước",command=lambda: go_step(-1)).pack(side="left")
    auto_btn=ttk.Button(stepcontrols,text="▶ Tự chạy",command=lambda: toggle_auto())
    auto_btn.pack(side="left",padx=6)
    ttk.Button(stepcontrols,text="Tiếp ›",command=lambda: go_step(1)).pack(side="left")
    ttk.Label(stepcontrols,text="Epoch minh họa:").pack(side="left",padx=(18,5))
    trace_spin=ttk.Spinbox(stepcontrols,from_=1,to=1000,width=7,textvariable=trace_epoch,command=lambda: render_step())
    trace_spin.pack(side="left")
    trace_spin.bind("<Return>",lambda _: render_step())
    ttk.Button(stepcontrols,text="Xem epoch",command=lambda: render_step()).pack(side="left",padx=4)
    ttk.Button(stepcontrols,text="Epoch được chọn",command=lambda: choose_epoch()).pack(side="left",padx=4)

    strip=ttk.Frame(steps_tab)
    strip.pack(fill="x",pady=(0,10))
    step_buttons=[]
    for i,label in enumerate(STEP_NAMES):
        strip.columnconfigure(i,weight=1,uniform="steps")
        btn=ttk.Button(strip,text=label,command=lambda s=i: set_step(s))
        btn.grid(row=0,column=i,sticky="ew",padx=2)
        step_buttons.append(btn)
    step_title=tk.StringVar(value="Các bước thuật toán")
    ttk.Label(steps_tab,textvariable=step_title,font=("Segoe UI",16,"bold")).pack(anchor="w",pady=(3,5))
    detailframe=ttk.Frame(steps_tab)
    detailframe.pack(fill="both",expand=True)
    detail=tk.Text(detailframe,wrap="word",bg=WHITE,fg=INK,relief="flat",font=("Consolas",11),padx=14,pady=12)
    scroll=ttk.Scrollbar(detailframe,orient="vertical",command=detail.yview)
    detail.configure(yscrollcommand=scroll.set,state="disabled")
    detail.pack(side="left",fill="both",expand=True)
    scroll.pack(side="right",fill="y")

    figure=Figure(figsize=(10,5),dpi=96,facecolor=WHITE)
    canvas=FigureCanvasTkAgg(figure, master=plots_tab)
    canvas.get_tk_widget().pack(fill="both",expand=True)

    def table(parent, specs):
        holder=ttk.Frame(parent)
        holder.pack(fill="both",expand=True)
        ids=[x[0] for x in specs]
        t=ttk.Treeview(holder,columns=ids,show="headings",selectmode="browse")
        for id_,title,width in specs:
            t.heading(id_,text=title)
            t.column(id_,width=width,minwidth=60,anchor="center" if id_!="metric" and id_!="feature" else "w",stretch=True)
        sy=ttk.Scrollbar(holder,orient="vertical",command=t.yview)
        sx=ttk.Scrollbar(holder,orient="horizontal",command=t.xview)
        t.configure(yscrollcommand=sy.set,xscrollcommand=sx.set)
        holder.columnconfigure(0,weight=1);holder.rowconfigure(0,weight=1)
        t.grid(row=0,column=0,sticky="nsew");sy.grid(row=0,column=1,sticky="ns");sx.grid(row=1,column=0,sticky="ew")
        t.tag_configure("even",background="#f4f7fb")
        t.tag_configure("wrong",background="#fff0f0",foreground="#a12832")
        return t
    ttk.Label(compare_tab,text="So sánh kết quả",font=("Segoe UI",14,"bold")).pack(anchor="w",pady=(0,6))
    cmp_note=tk.StringVar(value="Chọn “So sánh cả hai”.")
    ttk.Label(compare_tab,textvariable=cmp_note,foreground=MUTED,wraplength=1100).pack(anchor="w",pady=(0,10))
    compare_table=table(compare_tab,[("metric","Chỉ số",260),("manual","Thủ công (NumPy)",220),("library","Thư viện (sklearn)",220)])

    predbar=ttk.Frame(predict_tab)
    predbar.pack(fill="x",pady=(0,9))
    pred_summary=tk.StringVar(value="Chưa có dự đoán.")
    ttk.Label(predbar,textvariable=pred_summary,font=("Segoe UI",11,"bold")).pack(side="left")
    ttk.Label(predbar,text="Lọc:").pack(side="right",padx=5)
    pred_filter=ttk.Combobox(predbar,values=["Tất cả","Chỉ dự đoán đúng","Chỉ dự đoán sai"],state="readonly",textvariable=filter_var,width=20)
    pred_filter.pack(side="right")
    pred_filter.bind("<<ComboboxSelected>>",lambda _: render_predictions())
    prediction_table=table(predict_tab,[("id","Mẫu Test",90),("actual","Nhãn thực tế",140),("prob","Xác suất mua hàng",200),("pred","Nhãn dự đoán",150),("correct","Dự đoán đúng",150)])

    ttk.Label(weights_tab,text="Trọng số và Bias dùng cho Test",font=("Segoe UI",14,"bold")).pack(anchor="w",pady=(0,9))
    weights_table=table(weights_tab,[("feature","Đặc trưng",300),("manual","w / b — thủ công",220),("library","w / b — thư viện",220)])

    def clear(t):
        t.delete(*t.get_children())

    def launch(modes):
        if state["busy"]: return
        try:
            rate=float(lr_var.get())
            epochs=int(epoch_var.get())
            if not np.isfinite(rate) or rate<=0: raise ValueError("Learning rate phải lớn hơn 0.")
            if not 1<=epochs<=20000: raise ValueError("Số epoch / max_iter phải từ 1 đến 20.000.")
            suffix=DATASETS[dataset_var.get()]
            data, features=load_data(data_dir,suffix)
        except Exception as exc:
            messagebox.showerror("Không thể huấn luyện",str(exc),parent=root)
            return
        config=(suffix,rate,epochs,select_var.get())
        # XÓA KẾT QUẢ CŨ KHI THAY ĐỔI CẤU HÌNH
        if state.get("config")!=config: results.clear()
        state.update(config=config,busy=True,auto=False)
        refresh()
        auto_btn.configure(text="▶ Tự chạy")
        for control in controls: control.configure(state="disabled")
        progressbar["value"]=0
        status.set("Đang huấn luyện…")
        use_best=select_var.get()=="Loss Validation thấp nhất"
        def worker():
            try:
                for i,mode in enumerate(modes):
                    def report(msg,fraction):
                        events.put(("progress",msg,100*(i+fraction)/len(modes)))
                    if mode=="manual":
                        def report_epoch(epoch, total, loss, val_loss):
                            if epoch == 1 or epoch % max(1, total // 40) == 0 or epoch == total:
                                report(f"Thủ công: epoch {epoch:,}/{total:,} | Loss Validation {val_loss:.6f}", epoch / total)
                        res=train_manual(data,features,rate,epochs,use_best,report_epoch)
                    else:
                        report("Đang tối ưu bằng scikit-learn (L-BFGS)…",0)
                        res=train_library(data,features,epochs)
                    events.put(("result",mode,add_display_metrics(res)))
                events.put(("done",modes))
            except Exception as exc:
                events.put(("error",str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def finish():
        state["busy"]=False
        for control in controls:
            control.configure(state="readonly" if control in (dataset,selection) else "normal")

    def poll():
        try:
            while True:
                event=events.get_nowait()
                if event[0]=="progress":
                    status.set(event[1]);progressbar["value"]=event[2]
                elif event[0]=="result":
                    results[event[1]]=event[2]
                elif event[0]=="done":
                    finish()
                    mode=event[1][0]
                    state.update(mode=mode,step=0)
                    view_var.set(NAMES[mode])
                    trace_epoch.set("1")
                    progressbar["value"]=100
                    status.set("Hoàn thành huấn luyện.")
                    refresh()
                    if len(event[1])==2: nb.select(compare_tab)
                elif event[0]=="error":
                    finish();status.set("Huấn luyện thất bại.")
                    messagebox.showerror("Lỗi",event[1],parent=root)
        except queue.Empty:
            pass
        root.after(100,poll)

    def current():
        return results.get(state["mode"])

    def change_view():
        state.update(mode=next(k for k,v in NAMES.items() if v==view_var.get()),step=0,auto=False)
        auto_btn.configure(text="▶ Tự chạy")
        trace_epoch.set("1")
        refresh()

    def set_step(step):
        state["step"]=max(0,min(step,6))
        render_step()

    def go_step(delta):
        set_step(state["step"]+delta)

    def choose_epoch():
        result=current()
        if result and result["mode"]=="manual":
            trace_epoch.set(str(result["selected_epoch"]))
            if state["step"] in (0,6): state["step"]=1
            render_step()

    def toggle_auto():
        if not current(): return
        state["auto"]=not state["auto"]
        auto_btn.configure(text="■ Dừng" if state["auto"] else "▶ Tự chạy")
        if state["auto"]:
            if state["step"]==6: set_step(0)
            auto_tick()

    def auto_tick():
        if not state["auto"]: return
        if state["step"]>=6:
            state["auto"]=False
            auto_btn.configure(text="▶ Tự chạy")
            return
        go_step(1);root.after(1300,auto_tick)

    def render_step():
        result=current()
        for i,btn in enumerate(step_buttons):
            btn.configure(style="Primary.TButton" if i==state["step"] else "TButton")
        if not result:
            step_title.set("Chưa huấn luyện")
            content="Chọn dữ liệu và chạy thuật toán."
        else:
            manual=result["mode"]=="manual"
            step_names=STEP_NAMES if manual else ["1. Khởi tạo","2. Fit","3. Xác suất","4. Loss","5. Tham số","6. Kiểm định","7. Kết quả Test"]
            for btn,name in zip(step_buttons,step_names):btn.configure(text=name)
            trace_spin.configure(state="normal" if manual else "disabled",to=result.get("epochs",1))
            try: epoch=int(trace_epoch.get())
            except ValueError: epoch=1
            if manual:
                epoch=max(1,min(epoch,result["epochs"]));trace_epoch.set(str(epoch))
            step_title_text,content=detail_for(result,epoch,state["step"])
            step_title.set(step_title_text)
        detail.configure(state="normal")
        detail.delete("1.0","end");detail.insert("1.0",content)
        detail.configure(state="disabled")

    def render_predictions():
        clear(prediction_table)
        result=current()
        if not result:
            pred_summary.set("Chưa có kết quả Test.");return
        t=result["test"]
        predictions = t["Kết quả dự đoán"]
        pred_summary.set(
            f"Tổng số mẫu: {t['Tổng số mẫu kiểm tra']} | "
            f"Đúng: {t['Số mẫu dự đoán đúng']} | "
            f"Sai: {t['Số mẫu dự đoán sai']} | "
            f"Độ chính xác: {t['Độ chính xác']:.2%}"
        )
        for i, (y, p, pr, c) in enumerate(predictions.itertuples(index=False, name=None), 1):
            if filter_var.get()=="Chỉ dự đoán đúng" and not c: continue
            if filter_var.get()=="Chỉ dự đoán sai" and c: continue
            prediction_table.insert("","end",values=(i,int(y),f"{p:.6f}",int(pr),str(bool(c))),tags=("wrong",) if not c else (("even",) if i%2==0 else ()))

    def render_compare():
        clear(compare_table);clear(weights_table)
        ma,sk=results.get("manual"),results.get("sklearn")
        if ma and sk:
            pred_manual = ma["test"]["Kết quả dự đoán"]["Nhãn dự đoán"].to_numpy()
            pred_library = sk["test"]["Kết quả dự đoán"]["Nhãn dự đoán"].to_numpy()
            agree = int(np.sum(pred_manual == pred_library))
            cmp_note.set(f"Tập Test: {ma['test']['Tổng số mẫu kiểm tra']} mẫu · Khớp nhãn {agree}/{ma['test']['Tổng số mẫu kiểm tra']} mẫu. L-BFGS tối ưu Train.")
        else:
            cmp_note.set("Chạy cả hai thuật toán để so sánh.")
        def get(r,split,key,fmt):
            if not r:return "—"
            return fmt.format(r[split][key])
        specs=[("Loss Validation","val","loss","{:.6f}"),("Validation Accuracy","val","accuracy","{:.2%}"),
               ("Loss Test","test","Loss Test","{:.6f}"),("Test Accuracy","test","Độ chính xác","{:.2%}"),
               ("Precision lớp 1","test","precision","{:.2%}"),("Recall lớp 1","test","recall","{:.2%}"),
               ("F1-score lớp 1","test","f1","{:.2%}")]
        compare_table.insert("","end",values=("Số vòng lặp",ma["epochs"] if ma else "—",sk["iterations"] if sk else "—"))
        compare_table.insert("","end",values=("Epoch dùng Test",ma["selected_epoch"] if ma else "—","Mô hình sau fit" if sk else "—"),tags=("even",))
        for i,(label,split,key,fmt) in enumerate(specs):
            compare_table.insert("","end",values=(label,get(ma,split,key,fmt),get(sk,split,key,fmt)),tags=("even",) if i%2==1 else ())
        r=ma or sk
        if r:
            for i,f in enumerate(r["features"]+["bias"]):
                def fmtval(m):
                    if not m:return "—"
                    return f"{m['b'] if f=='bias' else m['w'][i]:.6f}"
                weights_table.insert("","end",values=(f,fmtval(ma),fmtval(sk)),tags=("even",) if i%2 else ())

    def refresh():
        result=current()
        if result:
            t,v=result["test"],result["val"]
            card_values=[(f"{v['accuracy']:.2%}",f"Loss: {v['loss']:.6f}"),(f"{t['Độ chính xác']:.2%}",f"Đúng {t['Số mẫu dự đoán đúng']}/{t['Tổng số mẫu kiểm tra']} mẫu"),
                         (f"{t['f1']:.2%}",f"Precision {t['precision']:.1%} | Recall {t['recall']:.1%}")]
            for (w2,d),(value,desc) in zip(card_labels,card_values):w2.configure(text=value);d.configure(text=desc)
            context_note.set(f"Epoch dùng Test: {result['selected_epoch']} / {result['epochs']}" if result["mode"]=="manual" else f"L-BFGS: {result['iterations']} vòng tối ưu, không có lịch sử epoch")
            draw_charts(figure,result)
            canvas.draw_idle()
        else:
            for v,d in card_labels:v.configure(text="—");d.configure(text="Chưa huấn luyện")
            context_note.set("Chưa huấn luyện.")
            figure.clear()
            ax=figure.add_subplot(111);ax.axis("off");ax.text(.5,.5,"Chưa có kết quả.",ha="center",va="center",transform=ax.transAxes)
            canvas.draw_idle()
        render_step();render_predictions();render_compare()

    refresh()
    root.after(100,poll)
    root.mainloop()


def self_test(data_dir, suffix):
    data, features=load_data(data_dir,suffix)
    a=add_display_metrics(train_manual(data,features,.1,1000,True))
    b=add_display_metrics(train_library(data,features,1000))
    for r in (a,b):
        t=r["test"]
        predictions = t["Kết quả dự đoán"]
        assert list(predictions.columns) == [
            "Nhãn thực tế", "Xác suất mua hàng", "Nhãn dự đoán", "Dự đoán đúng"
        ]
        assert t["cm"].sum() == t["Tổng số mẫu kiểm tra"] == len(predictions)
        assert predictions["Dự đoán đúng"].sum() == t["Số mẫu dự đoán đúng"]
        assert t["Số mẫu dự đoán đúng"] + t["Số mẫu dự đoán sai"] == len(predictions)
        for step in range(7):
            title,body=detail_for(r,1,step)
            assert title and body
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig=Figure(figsize=(10,5))
        draw_charts(fig,r);FigureCanvasAgg(fig).draw()
        print(f"{NAMES[r['mode']]}: Loss Validation {r['val']['loss']:.6f}; Test Accuracy {t['Độ chính xác']:.2%}; đúng {t['Số mẫu dự đoán đúng']}/{t['Tổng số mẫu kiểm tra']}")
    print(f"Epoch thủ công được chọn: {a['selected_epoch']}; sklearn: {b['iterations']} vòng.")
    print("Kiểm thử dữ liệu, hai thuật toán, nội dung các bước và biểu đồ: thành công.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--dataset-dir",type=Path,default=DATA_DIR)
    parser.add_argument("--suffix",default="fe_scaled")
    args=parser.parse_args()
    if args.self_test: self_test(args.dataset_dir,args.suffix)
    else: start_gui(args.dataset_dir)
