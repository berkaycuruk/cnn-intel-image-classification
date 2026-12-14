import torch.nn as nn
from torchvision import transforms

SIZE = 128
norm = transforms.Normalize([0.5] * 3, [0.5] * 3)
train_tf = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(), norm])
eval_tf = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(), norm])

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                         nn.ReLU(), nn.MaxPool2d(2))

class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.f = nn.Sequential(block(3, 32), block(32, 64), block(64, 128),
                               block(128, 256), nn.AdaptiveAvgPool2d(1))
        self.c = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, n))

    def forward(self, x):
        return self.c(self.f(x))