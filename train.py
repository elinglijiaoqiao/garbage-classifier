"""CLI 训练脚本 — 支持模型/策略切换，产出 .pt / .onnx / 训练日志 CSV。"""
import argparse
import os
import random
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler

from config import NUM_CLASSES, SUPPORTED_MODELS
from model_utils import create_model, freeze_backbone, get_param_groups, export_onnx
from data_utils import get_loaders


def parse_args():
    p = argparse.ArgumentParser(description="垃圾分类模型训练 — Phase 3 实拍泛化优化")
    p.add_argument("--model", required=True, choices=list(SUPPORTED_MODELS.keys()))
    p.add_argument("--mode", default="freeze", choices=["freeze", "full"])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--output_dir", default="checkpoints")
    p.add_argument("--input_shape", default="1,3,224,224")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_path", default=None)
    p.add_argument("--aug_level", type=int, default=0, choices=[0, 1, 2, 3])
    p.add_argument("--resume", type=str, default=None, help="checkpoint 路径，从此权重继续训练")
    p.add_argument("--early_stop_patience", type=int, default=5,
                   help="val_acc 连续 N 轮不创新高则停止")
    return p.parse_args()


def parse_input_shape(s: str) -> tuple:
    parts = [int(x) for x in s.split(",")]
    if len(parts) != 4:
        raise ValueError(f"input_shape 格式应为 N,C,H,W，实际: {s}")
    return tuple(parts)


def build_scheduler(optimizer, epochs: int):
    """CosineAnnealingLR，从初始 lr 余弦衰减到 0。"""
    return lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)


def linear_warmup(optimizer, warmup_epochs: int, current_epoch: int):
    """线性 warmup：lr 从 target×0.1 爬升到 target。"""
    if current_epoch >= warmup_epochs:
        return
    scale = 0.1 + 0.9 * (current_epoch / warmup_epochs)
    for pg in optimizer.param_groups:
        pg["lr"] = pg.get("base_lr", pg["lr"]) * scale


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    input_shape = parse_input_shape(args.input_shape)
    _, _, h, w = input_shape
    input_size = h
    tag = f"{args.model}_{args.mode}_aug{args.aug_level}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"配置: model={args.model} mode={args.mode} lr={args.lr} epochs={args.epochs} "
          f"aug_level={args.aug_level}")

    model = create_model(args.model, NUM_CLASSES)
    model = model.to(device)

    optimizer = None
    scheduler = None
    start_epoch = 0
    warmup_epochs = 0

    if args.resume:
        print(f"Resume 模式: 从 {args.resume} 加载权重")
        chk = torch.load(args.resume, map_location=device)

        # 兼容旧格式（纯 state_dict）和新格式（dict 含 model/optimizer/scheduler）
        if isinstance(chk, dict) and "model" in chk:
            model.load_state_dict(chk["model"])
            if "optimizer" in chk:
                optimizer = torch.optim.AdamW(
                    get_param_groups(model, args.model, args.lr)
                )
                # 保存构造函数设置的目标 lr（load_state_dict 会覆盖为 checkpoint 中的衰减值）
                target_lrs = [pg["lr"] for pg in optimizer.param_groups]
                optimizer.load_state_dict(chk["optimizer"])
                # 恢复目标 lr 并记录 base_lr 供 warmup 用
                for pg, tlr in zip(optimizer.param_groups, target_lrs):
                    pg["lr"] = tlr
                    pg["base_lr"] = tlr
                print(f"已加载 optimizer 状态，lr 覆盖为 backbone={args.lr/10:.1e} head={args.lr}")
            if "scheduler" in chk and chk["scheduler"] is not None:
                scheduler = build_scheduler(optimizer, args.epochs)
                scheduler.load_state_dict(chk["scheduler"])
                print("已加载 scheduler 状态")
            start_epoch = chk.get("epoch", 0)
            print(f"从 epoch {start_epoch} 之后继续训练")
        else:
            # 旧格式：纯 state_dict
            model.load_state_dict(chk)
            print("检测到旧格式 checkpoint，将新建 optimizer")
    else:
        if args.mode == "freeze":
            freeze_backbone(model, args.model)

    # 若未从 checkpoint 恢复 optimizer，则新建
    if optimizer is None:
        if args.mode == "full":
            optimizer = torch.optim.AdamW(
                get_param_groups(model, args.model, args.lr)
            )
            for pg in optimizer.param_groups:
                pg["base_lr"] = pg["lr"]
            print(f"差分学习率: backbone={args.lr/10:.1e} head={args.lr}")
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
            for pg in optimizer.param_groups:
                pg["base_lr"] = pg["lr"]

    # 若未从 checkpoint 恢复 scheduler，则新建
    if scheduler is None:
        scheduler = build_scheduler(optimizer, args.epochs)

    if args.resume:
        warmup_epochs = 5
        print(f"启用 {warmup_epochs} 轮 linear warmup（lr 从 target×0.1 爬升）")

    criterion = nn.CrossEntropyLoss()

    # 数据 — input_size 由 input_shape 驱动，训练与 ONNX 导出统一
    train_loader, val_loader = get_loaders(
        args.batch_size, NUM_CLASSES, input_size=input_size, data_path=args.data_path,
        aug_level=args.aug_level,
    )

    # 训练
    csv_path = os.path.join(args.output_dir, f"{tag}_log.csv")
    with open(csv_path, "w") as f:
        f.write("epoch,train_loss,train_acc,val_loss,val_acc,is_best\n")

    best_val_acc = 0.0
    best_epoch = 0
    best_pt_path = None
    patience_counter = 0

    for epoch in range(start_epoch + 1, args.epochs + 1):
        # warmup
        if warmup_epochs > 0 and epoch - start_epoch - 1 < warmup_epochs:
            linear_warmup(optimizer, warmup_epochs, epoch - start_epoch - 1)

        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
            train_correct += (outputs.argmax(1) == y).sum().item()
            train_total += x.size(0)

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                outputs = model(x)
                loss = criterion(outputs, y)
                val_loss += loss.item() * x.size(0)
                val_correct += (outputs.argmax(1) == y).sum().item()
                val_total += x.size(0)

        scheduler.step()

        tl, ta = train_loss / train_total, train_correct / train_total
        vl, va = val_loss / val_total, val_correct / val_total

        is_best = va > best_val_acc
        if is_best:
            best_val_acc = va
            best_epoch = epoch
            patience_counter = 0
            best_pt_path = os.path.join(args.output_dir, f"{tag}_best_ep{epoch}.pt")
            chk_dict = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_val_acc": best_val_acc,
            }
            torch.save(chk_dict, best_pt_path)
        else:
            patience_counter += 1

        print(f"Epoch {epoch}/{args.epochs} | "
              f"train_loss: {tl:.4f}  train_acc: {ta:.2%}  "
              f"val_loss: {vl:.4f}  val_acc: {va:.2%}  "
              f"lr: {optimizer.param_groups[-1]['lr']:.2e}"
              f"{'  *BEST*' if is_best else ''}")

        with open(csv_path, "a") as f:
            f.write(f"{epoch},{tl:.6f},{ta:.6f},{vl:.6f},{va:.6f},{is_best}\n")

        if patience_counter >= args.early_stop_patience:
            print(f"早停触发: 连续 {args.early_stop_patience} 轮 val_acc 未创新高")
            break

    print(f"\nBest Epoch: {best_epoch}, Best Val Acc: {best_val_acc:.2%}")

    # 保存最终权重（用 best checkpoint 覆盖）
    pt_path = os.path.join(args.output_dir, f"{tag}.pt")
    if best_pt_path and best_pt_path != pt_path:
        shutil.copy(best_pt_path, pt_path)
        print(f"最终权重（best ep{best_epoch}）: {os.path.abspath(pt_path)}")
    elif not os.path.exists(pt_path):
        torch.save(model.state_dict(), pt_path)

    # ONNX 导出 — 用 best checkpoint 的权重恢复模型
    if best_pt_path:
        chk = torch.load(best_pt_path, map_location="cpu")
        model.load_state_dict(chk["model"])

    onnx_path = os.path.join(args.output_dir, f"{tag}.onnx")
    original_device = next(model.parameters()).device
    model = model.to("cpu")
    export_onnx(model, onnx_path, input_shape)
    model = model.to(original_device)

    # 汇总输出
    print(f"\n=== 训练完成，交付物 ===")
    print(f"Best Val Acc: {best_val_acc:.2%} at epoch {best_epoch}")
    print(f"权重: {os.path.abspath(pt_path)}")
    print(f"ONNX:  {os.path.abspath(onnx_path)}")
    print(f"日志:  {os.path.abspath(csv_path)}")


if __name__ == "__main__":
    main()
