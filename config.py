"""全局配置：超参数、常量、模型注册表。"""
from torchvision import models

NUM_CLASSES = 6
INPUT_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

SUPPORTED_MODELS = {
    "resnet18": {
        "builder": lambda: models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1),
        "classifier_attr": "fc",
    },
    "mobilenet_v2": {
        "builder": lambda: models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1),
        "classifier_attr": "classifier",
    },
    "mobilenet_v3_small": {
        "builder": lambda: models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
        "classifier_attr": "classifier",
    },
}

# —— 数据增强分层配置 ——
BASE_AUG_STRENGTH = {
    "rotation_range": (-15, 15),
    "color_jitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.05},
    "blur": {"kernel": 5, "sigma": (0.1, 2.0)},
}

AUG_LEVEL_CFG = {
    0: {"rot": False, "color": False, "blur": False},
    1: {"rot": True,  "color": False, "blur": False},
    2: {"rot": True,  "color": True,  "blur": False},
    3: {"rot": True,  "color": True,  "blur": True},
}
