# -*- coding: utf-8 -*-
"""MNIST 模型定义 —— 与 hw1_mlp / hw2_cnn 训练脚本中的类**逐层一致**。

权重文件（最优模型权重.pt）里的 state_dict 键为：
    MLP: net.1 / net.4 / net.7   （self.net 里的三个 Linear）
    CNN: features.0 / features.3 + classifier.1 / classifier.3
因此这里的层顺序与 Dropout 配置必须与训练脚本完全相同，否则加载会报键不匹配。
"""

from __future__ import annotations

import torch.nn as nn

NUM_CLASSES = 10


class MLP(nn.Module):
    """作业1 全连接网络：784 -> 256 -> 128 -> 10（含 Dropout 0.2，与训练一致）。"""

    def __init__(self, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                     # [B,1,28,28] -> [B,784]
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """作业2 卷积网络（课件同款）：两组 [Conv-ReLU-MaxPool] + 分类头。

    训练时 DROPOUT = 0.0，因此 classifier 只有 4 个子层（无 Dropout），
    与 state_dict 的 classifier.1 / classifier.3 键对应。
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        head = [nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU()]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(128, NUM_CLASSES))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        return self.classifier(self.features(x))


def build(model_id: str) -> nn.Module:
    """按作业 id 构建网络。model_id: 'hw1' | 'hw2'。"""
    if model_id == "hw1":
        return MLP()
    if model_id == "hw2":
        return CNN()
    raise ValueError(f"未知模型 id：{model_id}")
