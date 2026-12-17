import torch
import torch.nn as nn
from torchvision import models

MODEL_NAMES = ("cnn", "resnet18", "mobilenet_v3")


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class VehicleCNN(nn.Module):
    def __init__(self, num_classes, channels=(32, 64, 128, 256, 384), dropout=0.4):
        super().__init__()
        layers, c_in = [], 3
        for c in channels:
            layers.append(conv_block(c_in, c))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c_in, 256),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name, num_classes, pretrained=False):
    if name == "cnn":
        return VehicleCNN(num_classes)
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
        return m
    if name == "mobilenet_v3":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    raise ValueError(f"Nieznany model: {name}")


def target_layer(model, name):
    if name == "cnn":
        return model.features[-1]
    if name == "resnet18":
        return model.layer4
    if name == "mobilenet_v3":
        return model.features[-1]
    raise ValueError(name)


def backbone_params(model, name):
    if name == "resnet18":
        head = set(id(p) for p in model.fc.parameters())
    elif name == "mobilenet_v3":
        head = set(id(p) for p in model.classifier.parameters())
    else:
        return []
    return [p for p in model.parameters() if id(p) not in head]


def save_checkpoint(path, model, name, classes, img_size, history, metrics=None):
    torch.save({
        "state_dict": model.state_dict(),
        "model_name": name,
        "classes": classes,
        "img_size": img_size,
        "history": history,
        "metrics": metrics or {},
    }, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
