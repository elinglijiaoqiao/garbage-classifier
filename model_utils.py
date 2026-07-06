"""模型加载、分类头适配、冻结、ONNX 导出。"""
import torch
import torch.nn as nn
from config import SUPPORTED_MODELS, NUM_CLASSES as DEFAULT_NUM_CLASSES


def create_model(name: str, num_classes: int = DEFAULT_NUM_CLASSES) -> nn.Module:
    """加载 torchvision 预训练模型，替换分类头为 num_classes 维输出。"""
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"不支持的模型: {name}，可选 {list(SUPPORTED_MODELS.keys())}")

    info = SUPPORTED_MODELS[name]
    model = info["builder"]()
    attr = info["classifier_attr"]
    classifier = getattr(model, attr)

    if isinstance(classifier, nn.Sequential):
        # 找到 Sequential 中最后一个 nn.Linear 并替换
        linear_indices = [i for i, child in enumerate(classifier) if isinstance(child, nn.Linear)]
        if not linear_indices:
            raise ValueError(f"模型 {name} 的 {attr} 中未找到 Linear 层")
        last_idx = linear_indices[-1]
        in_features = classifier[last_idx].in_features
        classifier[last_idx] = nn.Linear(in_features, num_classes)
    else:
        in_features = classifier.in_features
        setattr(model, attr, nn.Linear(in_features, num_classes))

    return model


def freeze_backbone(model: nn.Module, name: str) -> None:
    """冻结主干特征提取层，仅保留分类头可训练。"""
    info = SUPPORTED_MODELS[name]
    classifier_attr = info["classifier_attr"]

    for param_name, param in model.named_parameters():
        if classifier_attr not in param_name:
            param.requires_grad = False

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"已冻结主干，冻结 {total - trainable} 参数，可训练 {trainable} 参数")


def get_param_groups(model: nn.Module, name: str, lr: float) -> list:
    """按分类头属性拆分 backbone/head 参数组，用于差分学习率。"""
    info = SUPPORTED_MODELS[name]
    classifier_attr = info["classifier_attr"]

    head_params = []
    backbone_params = []
    for param_name, param in model.named_parameters():
        if classifier_attr in param_name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    return [
        {"params": backbone_params, "lr": lr / 10},
        {"params": head_params, "lr": lr},
    ]


def export_onnx(model: nn.Module, path: str, input_shape: tuple = (1, 3, 224, 224)) -> None:
    """导出 ONNX 并用 onnxruntime 加载校验。"""
    import onnxruntime as ort

    model.eval()
    dummy = torch.randn(*input_shape)

    torch.onnx.export(
        model, dummy, path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=14,
        dynamo=False,
    )

    try:
        session = ort.InferenceSession(path)
        outputs = session.run(None, {"input": dummy.numpy()})
        assert len(outputs) == 1 and outputs[0].shape[0] == input_shape[0], "ONNX 输出维度异常"
    except Exception as e:
        raise RuntimeError(f"ONNX 校验失败: {e}")
