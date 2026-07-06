# 垃圾分类模型部署说明

## 模型信息

- **架构**: MobileNetV2 (torchvision official)
- **ONNX opset**: 14
- **精度**: FP32

## 输入规格

| 项目 | 值 |
|------|-----|
| Shape | `[batch, 3, 224, 224]` (batch 维动态) |
| 通道顺序 | RGB (不是 BGR) |
| 像素范围 | [0, 1] (ToTensor 已归一化) |
| 归一化 | `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` |

### 预处理步骤（严格顺序）

1. Resize 图片到 224×224
2. 像素值除以 255，转为 [0, 1] 范围
3. 按通道做标准化: `(x - mean) / std`

### Python 预处理示例

```python
from PIL import Image
from torchvision import transforms

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),                    # [0,255] → [0,1] 并转 CHW
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

img = Image.open("photo.jpg").convert("RGB")
tensor = preprocess(img).unsqueeze(0)  # shape: [1, 3, 224, 224]
```

### 移动端预处理（无 PyTorch）

```
1. Bitmap resize → 224×224
2. 每个像素 / 255.0
3. R 通道: (pixel - 0.485) / 0.229
   G 通道: (pixel - 0.456) / 0.224
   B 通道: (pixel - 0.406) / 0.225
4. 排成 [1, 3, 224, 224] CHW 格式送入模型
```

## 输出规格

| 项目 | 值 |
|------|-----|
| Shape | `[batch, 6]` (batch 维动态) |
| 含义 | 6 个类别的 logits (原始分数，未过 softmax) |

### 类别索引映射

| 索引 | 类别 | 中文 |
|------|------|------|
| 0 | biological | 厨余垃圾 |
| 1 | cardboard | 纸板 |
| 2 | glass | 玻璃 |
| 3 | metal | 金属 |
| 4 | paper | 纸张 |
| 5 | plastic | 塑料 |

取 `argmax(logits, axis=1)` 即得预测类别索引。

## ONNX Runtime 调用示例

```python
import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("model.onnx")
# input_array shape: [1, 3, 224, 224], dtype: float32
outputs = session.run(None, {"input": input_array})
logits = outputs[0]           # shape: [1, 6]
pred_class = logits.argmax()  # 0-5
```
