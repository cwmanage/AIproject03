# -*- coding: utf-8 -*-
"""数据划分 —— 逐行复刻 hw1_mlp/mnist_mlp.py 的 load_datasets() 划分逻辑。

口径（老师要求 + 课件 Digits 案例同构）：
    只使用官方训练包 train=True 的 60000 张，两刀 8:2 ——
        第一刀 test_size=0.2 -> 测试集 12000
        第二刀：剩余 48000 再 test_size=0.2 -> 训练集 38400 / 验证集 9600
    random_state=42 + stratify，保证与训练时得到的测试集**逐张相同**。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42
TEST_RATIO = 0.2
VAL_RATIO = 0.2

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def _targets_array(dataset) -> np.ndarray:
    """兼容不同 torchvision 版本：targets 可能是 Tensor 也可能是 ndarray。"""
    t = dataset.targets
    return np.asarray(t.numpy() if hasattr(t, "numpy") else t)


def load_official_train():
    """加载官方训练包（train=True，本项目所有数据都来自这里）。"""
    from torchvision import datasets, transforms

    tf = transforms.ToTensor()
    ds = datasets.MNIST(root=str(DATA_DIR), train=True, download=True, transform=tf)
    return ds


def load_test_split():
    """返回 (test_images, y_test, test_indices)。

    test_images: np.ndarray [12000,28,28] uint8 原始灰度（0~255），
                 来自官方训练包 .data（未经 ToTensor），仅供展示与推理。
    """
    from torchvision import datasets

    ds = datasets.MNIST(root=str(DATA_DIR), train=True, download=True)
    y_all = _targets_array(ds)
    idx_all = np.arange(len(y_all))

    idx_rest, idx_te = train_test_split(
        idx_all, test_size=TEST_RATIO, random_state=SEED, stratify=y_all
    )
    idx_tr, idx_va = train_test_split(
        idx_rest, test_size=VAL_RATIO, random_state=SEED, stratify=y_all[idx_rest]
    )

    images = np.asarray(ds.data)[idx_te]           # [12000,28,28] uint8
    return images, y_all[idx_te], idx_te
