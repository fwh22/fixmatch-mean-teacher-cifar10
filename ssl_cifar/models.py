"""CIFAR-sized networks. No pretrained weights or downloads."""
from torch import Tensor, nn


def conv(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)


class WideBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.pre = nn.Sequential(nn.BatchNorm2d(cin), nn.LeakyReLU(0.1))
        self.branch = nn.Sequential(
            conv(cin, cout, stride),
            nn.BatchNorm2d(cout),
            nn.LeakyReLU(0.1),
            conv(cout, cout),
        )
        self.project = None
        if cin != cout or stride != 1:
            self.project = nn.Conv2d(cin, cout, 1, stride=stride, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        y = self.pre(x)
        skip = x if self.project is None else self.project(y)
        return skip + self.branch(y)


def build_model(name: str) -> nn.Module:
    if name == "tiny":
        # Small enough for quick CPU checks.
        net = nn.Sequential(
            conv(3, 16, 2), nn.BatchNorm2d(16), nn.ReLU(),
            conv(16, 32, 2), nn.BatchNorm2d(32), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10),
        )
    elif name == "wrn28-2":
        layers = [conv(3, 16)]
        cin = 16
        for cout, stride in [(32, 1), (64, 2), (128, 2)]:
            layers.append(WideBlock(cin, cout, stride))
            layers.extend(WideBlock(cout, cout, 1) for _ in range(3))
            cin = cout
        net = nn.Sequential(
            *layers, nn.BatchNorm2d(cin), nn.LeakyReLU(0.1),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(cin, 10),
        )
    else:
        raise ValueError(f"unknown model: {name}")
    for module in net.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, a=0.1, nonlinearity="leaky_relu")
    return net
