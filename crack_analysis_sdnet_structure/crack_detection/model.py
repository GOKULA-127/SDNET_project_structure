import torch
import torch.nn as nn
from torchvision import models


class CrackClassifier(nn.Module):
    def __init__(self):
        super(CrackClassifier, self).__init__()

        # Load MobileNetV2 pretrained model
        self.model = models.mobilenet_v2(pretrained=True)

        # Change final classifier for 2 classes
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, 2)

    def forward(self, x):
        return self.model(x)