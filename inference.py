"""单张图片推理 — 支持 .pt / .onnx 模型，输出类别标签和置信度。"""
import argparse
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from config import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE

CLASSES = ["biological", "cardboard", "glass", "metal", "paper", "plastic"]


def preprocess(image_path: str) -> torch.Tensor:
    """读取图片并做推理前预处理，返回 [1, C, H, W] tensor。"""
    img = Image.open(image_path).convert("RGB")
    t = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return t(img).unsqueeze(0)


def predict_pt(model_path: str, x: torch.Tensor) -> np.ndarray:
    """加载 .pt 权重并用 PyTorch 推理，返回 softmax 概率。"""
    from config import SUPPORTED_MODELS
    from model_utils import create_model

    # 从文件名推断模型架构
    fname = model_path.replace("\\", "/").split("/")[-1]
    arch = None
    for key in SUPPORTED_MODELS:
        if fname.startswith(key):
            arch = key
            break
    if arch is None:
        # 默认 mobilenet_v2
        arch = "mobilenet_v2"

    model = create_model(arch, len(CLASSES))
    chk = torch.load(model_path, map_location="cpu", weights_only=True)
    state_dict = chk.get("model", chk) if isinstance(chk, dict) else chk
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
    return probs.numpy().flatten()


def predict_onnx(onnx_path: str, x: torch.Tensor) -> np.ndarray:
    """加载 .onnx 模型并用 onnxruntime 推理，返回 softmax 概率。"""
    import onnxruntime as ort

    session = ort.InferenceSession(onnx_path)
    outputs = session.run(None, {"input": x.numpy().astype(np.float32)})
    logits = outputs[0]
    # softmax
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs.flatten()


def main():
    p = argparse.ArgumentParser(description="垃圾分类单张图片推理")
    p.add_argument("image", help="图片路径")
    p.add_argument("--model", default="checkpoints/mobilenet_v2_full_aug2.onnx",
                   help="模型路径 (.pt 或 .onnx)")
    p.add_argument("--topk", type=int, default=3, help="显示前 k 个预测")
    args = p.parse_args()

    x = preprocess(args.image)
    print(f"图片: {args.image}")
    print(f"模型: {args.model}")

    if args.model.endswith(".onnx"):
        probs = predict_onnx(args.model, x)
    else:
        probs = predict_pt(args.model, x)

    # Top-k 排序
    order = np.argsort(probs)[::-1]
    print(f"\n{'Rank':<6}{'Class':<16}{'Confidence':<12}")
    print("-" * 34)
    for rank, idx in enumerate(order[:args.topk], 1):
        print(f"{rank:<6}{CLASSES[idx]:<16}{probs[idx]:.4f}")

    top1 = CLASSES[order[0]]
    top1_conf = probs[order[0]]
    print(f"\n→ 预测结果: {top1} (置信度 {top1_conf:.2%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
