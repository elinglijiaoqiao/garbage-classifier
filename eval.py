"""评估与可视化 — 汇总四组实验日志，生成训练曲线对比图和指标表。"""
import glob
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import pandas as pd
import seaborn as sns
from config import NUM_CLASSES, IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE, SUPPORTED_MODELS
from model_utils import create_model
from data_utils import build_val_transform

GROUPS = {
    "A": ("ResNet18 + Freeze",     "checkpoints/resnet18_freeze_log.csv"),
    "B": ("MobileNetV2 + Freeze",  "checkpoints/mobilenet_v2_freeze_log.csv"),
    "C": ("MobileNetV2 + Full",    "checkpoints/mobilenet_v2_full_log.csv"),
    "D": ("MobileNetV3-S + Full",  "checkpoints/mobilenet_v3_small_full_log.csv"),
}

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({"font.size": 11, "figure.dpi": 150})


def load_log(path):
    """读取 CSV 日志，返回 {epoch, train_loss, train_acc, val_loss, val_acc} 的 numpy 数组。"""
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return {
        "epoch": data[:, 0].astype(int),
        "train_loss": data[:, 1],
        "train_acc": data[:, 2],
        "val_loss": data[:, 3],
        "val_acc": data[:, 4],
    }


def plot_training_curves(all_logs):
    """四组训练曲线对比：2x2 子图 (train_loss, val_loss, train_acc, val_acc)。"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = {"A": "#2196F3", "B": "#4CAF50", "C": "#FF9800", "D": "#E91E63"}
    metrics = [
        ("train_loss", "Train Loss"),
        ("val_loss",   "Val Loss"),
        ("train_acc",  "Train Accuracy"),
        ("val_acc",    "Val Accuracy"),
    ]

    for (key, metric_name), ax in zip(metrics, axes.flat):
        for tag, (label, _) in GROUPS.items():
            if tag not in all_logs:
                continue
            log = all_logs[tag]
            ax.plot(log["epoch"], log[key], color=colors[tag],
                    marker="o", markersize=4, linewidth=1.5, label=f"{tag}: {label}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric_name)
        ax.set_title(metric_name)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Phase 3 — Training Curves: Four-group Comparison", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "training_curves.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"训练曲线图已保存: {path}")
    return path


def plot_comparison_bars(all_logs):
    """每组最优 val_acc 柱状图 + 最优 train_acc 柱状图。"""
    fig, ax = plt.subplots(figsize=(8, 5))
    tags = [t for t in GROUPS if t in all_logs]
    labels = [GROUPS[t][0] for t in tags]
    best_val = [all_logs[t]["val_acc"].max() for t in tags]
    best_train = [all_logs[t]["train_acc"].max() for t in tags]

    x = np.arange(len(tags))
    width = 0.35
    bars1 = ax.bar(x - width / 2, best_train, width, label="Best Train Acc",
                   color="#2196F3", edgecolor="white")
    bars2 = ax.bar(x + width / 2, best_val, width, label="Best Val Acc",
                   color="#E91E63", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Accuracy")
    ax.set_title("Phase 3 — Best Accuracy Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.05)

    for bar, val in zip(bars1, best_train):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.1%}", ha="center", fontsize=9)
    for bar, val in zip(bars2, best_val):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.1%}", ha="center", fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "comparison_bars.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"对比柱状图已保存: {path}")
    return path


def print_summary_table(all_logs):
    """打印 LaTeX 格式汇总表到 stdout 和文件。"""
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\begin{tabular}{@{}lrrrrr@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{组别} & \textbf{模型 + 策略} & \textbf{最优 Train Acc} & "
                  r"\textbf{最优 Val Acc} & \textbf{最低 Val Loss} & \textbf{参数量} \\")
    lines.append(r"\midrule")

    param_counts = {
        "A": "11.18M", "B": "2.23M", "C": "2.23M", "D": "1.53M",
    }

    for tag, (label, _) in GROUPS.items():
        if tag not in all_logs:
            continue
        log = all_logs[tag]
        best_train = log["train_acc"].max()
        best_val = log["val_acc"].max()
        best_val_epoch = log["epoch"][log["val_acc"].argmax()]
        min_val_loss = log["val_loss"].min()
        lines.append(f"    {tag} & {label} & {best_train:.1%} & "
                     f"{best_val:.1%} (E{best_val_epoch}) & {min_val_loss:.4f} & "
                     f"{param_counts.get(tag, '—')} \\\\".replace("%", "\\%"))

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\caption{Phase 2 四组对照实验结果汇总}")
    lines.append(r"\end{table}")

    latex_table = "\n".join(lines)
    print("\n" + latex_table)

    table_path = os.path.join(OUTPUT_DIR, "summary_table.tex")
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(latex_table)
    print(f"汇总表已保存: {table_path}")
    return latex_table


def evaluate_model(model_path: str, test_path: str, aug_level: int,
                   output_dir: str = OUTPUT_DIR):
    """加载模型，在测试集上评估并产出混淆矩阵 + 坏样本 CSV。

    Returns:
        dict: {"acc": float, "per_class": dict, "report": str}
    """
    if not os.path.exists(test_path):
        print(f"测试集路径不存在: {test_path}，跳过评估")
        return {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 从文件名推断 model name
    basename = os.path.splitext(os.path.basename(model_path))[0]
    model_name = None
    for key in SUPPORTED_MODELS:
        if key in basename:
            model_name = key
            break
    if model_name is None:
        raise ValueError(f"无法从文件名 {basename} 推断模型名称")

    # 加载模型
    model = create_model(model_name, NUM_CLASSES)
    chk = torch.load(model_path, map_location=device)
    if isinstance(chk, dict) and "model" in chk:
        state_dict = chk["model"]
    else:
        state_dict = chk
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    # 数据
    transform = build_val_transform(INPUT_SIZE)
    dataset = datasets.ImageFolder(test_path, transform=transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    classes = dataset.classes

    all_preds, all_labels = [], []
    all_confidences = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            probs = torch.softmax(outputs, dim=1)
            confs, preds = probs.max(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())
            all_confidences.extend(confs.cpu().tolist())

    # 记录图片路径
    all_paths = [dataset.samples[i][0] for i in range(len(dataset))]

    # 指标
    acc = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=classes, output_dict=True)
    report_str = classification_report(all_labels, all_preds, target_names=classes)

    print(f"\n=== 评估结果 (aug_level={aug_level}) ===")
    print(f"Test Accuracy: {acc:.2%}")
    print(report_str)

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — aug_level={aug_level} (Acc={acc:.2%})")
    cm_path = os.path.join(output_dir, f"confusion_matrix_aug{aug_level}.png")
    fig.savefig(cm_path, bbox_inches="tight")
    plt.close(fig)
    print(f"混淆矩阵已保存: {cm_path}")

    # 坏样本收集
    errors = []
    for i, (true_lb, pred_lb) in enumerate(zip(all_labels, all_preds)):
        if true_lb != pred_lb:
            true_name = classes[true_lb]
            pred_name = classes[pred_lb]
            pair = {true_name, pred_name}

            # error_type 自动分类
            if pair <= {"Glass", "Plastic"}:
                error_type = "glass_plastic_confuse"
            elif pair <= {"Cardboard", "Paper"}:
                error_type = "cardboard_paper_confuse"
            else:
                error_type = "other"

            errors.append({
                "image_path": all_paths[i],
                "true_label": true_name,
                "pred_label": pred_name,
                "confidence": f"{all_confidences[i]:.4f}",
                "error_type": error_type,
            })

    if errors:
        df = pd.DataFrame(errors)
        err_path = os.path.join(output_dir, f"error_cases_aug{aug_level}.csv")
        df.to_csv(err_path, index=False)
        print(f"坏样本已保存: {err_path} ({len(errors)} 张)")

        # 按 error_type 统计
        type_counts = df["error_type"].value_counts()
        for t, c in type_counts.items():
            print(f"  {t}: {c}")
    else:
        print("无分类错误样本")

    return {"acc": acc, "per_class": report, "report": report_str}


def main():
    all_logs = {}
    for tag, (label, csv_path) in GROUPS.items():
        if not os.path.exists(csv_path):
            print(f"跳过 {tag} ({label}): 日志文件不存在 ({csv_path})")
            continue
        all_logs[tag] = load_log(csv_path)
        log = all_logs[tag]
        best_epoch = log["epoch"][log["val_acc"].argmax()]
        print(f"{tag} ({label}): best_val_acc={log['val_acc'].max():.2%} "
              f"at epoch {best_epoch}, min_val_loss={log['val_loss'].min():.4f}")

    if not all_logs:
        print("没有找到任何训练日志，请先运行训练脚本。")
        return

    plot_training_curves(all_logs)
    plot_comparison_bars(all_logs)
    print_summary_table(all_logs)

    # —— Phase 3: 测试集评估（数据到位后启用） ——
    test_root = "data/test_real"
    if os.path.exists(test_root):
        for tag, (label, csv_path) in GROUPS.items():
            if tag not in all_logs:
                continue
            pt_path = csv_path.replace("_log.csv", ".pt")
            if os.path.exists(pt_path):
                evaluate_model(pt_path, test_root, 0, OUTPUT_DIR)

    # 同时评估 Phase 3 产出的 aug 模型
    for pt_file in sorted(glob.glob("checkpoints/*_aug*.pt")):
        if "_best_ep" in pt_file:
            continue  # 跳过中间 best checkpoint，只评最终
        basename = os.path.splitext(os.path.basename(pt_file))[0]
        # 从文件名提取 aug_level
        aug_level = int(basename.split("_aug")[-1])
        if os.path.exists(test_root):
            evaluate_model(pt_file, test_root, aug_level, OUTPUT_DIR)


if __name__ == "__main__":
    main()
