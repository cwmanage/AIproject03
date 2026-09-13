# -*- coding: utf-8 -*-
"""推理封装 —— 加载两份作业训练好的权重，提供画板预测与测试集样本服务。

画板图像预处理（对齐 MNIST 官方口径，显著提升手写识别质量）：
    1. 输入 28x28 灰度（0~1，白=笔迹）
    2. 裁出笔迹的包围盒（bounding box）
    3. 等比缩放到 20x20（保持长宽比，MNIST 原始数字即如此）
    4. 粘贴到 28x28 画布的几何中心
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .models import build
from .split import load_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
ART_DIR = BASE_DIR / "artifacts"

MODEL_META = {
    "hw1": {
        "title": "作业1 · 全连接神经网络（MLP）",
        "route": "/",
        "other": "hw2",
        "script": "mnist_mlp.py",
        "art_dir": "hw1",          # artifacts/ 下的子目录
    },
    "hw2": {
        "title": "作业2 · 卷积神经网络（CNN）",
        "route": "/cnn",
        "other": "hw1",
        "script": "mnist_cnn.py",
        "art_dir": "hw2",
    },
}


class ModelBundle:
    """一个作业的推理包：权重 + 元信息 + 预处理。"""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.meta = MODEL_META[model_id]
        self.ckpt_path = ART_DIR / self.meta["art_dir"] / "最优模型权重.pt"

        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.best_epoch = int(ck.get("epoch", -1))
        self.best_val_loss = float(ck.get("val_loss", float("nan")))
        self.best_val_acc = float(ck.get("val_acc", float("nan")))

        self.model = build(model_id)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict_probs(self, images01: np.ndarray) -> np.ndarray:
        """输入 [B,28,28] float(0~1)，返回 [B,10] softmax 概率。"""
        x = torch.from_numpy(images01.astype(np.float32))[:, None, :, :]   # [B,1,28,28]
        logits = self.model(x)
        return torch.softmax(logits, dim=1).numpy()

    def predict_one(self, img28) -> dict:
        """画板预测入口：img28 为 [28,28] 灰度 0~1（白=笔迹）。"""
        processed = preprocess_handwriting(img28)
        probs = self.predict_probs(processed[None, :, :])[0]
        pred = int(probs.argmax())
        return {
            "pred": pred,
            "confidence": float(probs[pred]),
            "probs": [float(p) for p in probs],
            "processed": processed.tolist(),      # 预处理后的图，前端可回显
        }


def preprocess_handwriting(img28: np.ndarray) -> np.ndarray:
    """裁剪包围盒 -> 等比缩放 20x20 -> 居中到 28x28。"""
    img = np.asarray(img28, dtype=np.float32)
    if img.max() > 1.0:
        img = img / 255.0

    mask = img > 0.1
    if not mask.any():                             # 空画板：直接返回全零
        return np.zeros((28, 28), dtype=np.float32)

    rows, cols = np.where(mask)
    r0, r1 = rows.min(), rows.max() + 1
    c0, c1 = cols.min(), cols.max() + 1
    crop = img[r0:r1, c0:c1]

    pil = Image.fromarray((crop * 255).astype(np.uint8))
    w, h = pil.size
    scale = 20.0 / max(w, h)                       # 等比缩放，最长边到 20
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    pil = pil.resize((nw, nh), Image.BILINEAR)

    canvas = Image.new("L", (28, 28), color=0)
    canvas.paste(pil, ((28 - nw) // 2, (28 - nh) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def image_to_b64(img28: np.ndarray) -> str:
    """28x28 uint8 -> PNG base64（白底黑字显示，便于人看）。"""
    pil = Image.fromarray(np.asarray(img28, dtype=np.uint8))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class SampleService:
    """测试集样本服务：与训练完全一致的 test 12000 里抽样，两模型分别预测。"""

    def __init__(self):
        self.images, self.labels, self.indices = load_test_split()
        self._bundles: dict[str, ModelBundle] = {}

    def bundle(self, model_id: str) -> ModelBundle:
        if model_id not in self._bundles:
            self._bundles[model_id] = ModelBundle(model_id)
        return self._bundles[model_id]

    def draw(self, model_id: str, n: int = 8, rng: np.random.Generator | None = None):
        """随机抽 n 张测试图，返回画板预测所需的一切。"""
        rng = rng or np.random.default_rng()
        pick = rng.choice(len(self.images), size=min(n, len(self.images)), replace=False)
        imgs = self.images[pick]                                   # [n,28,28] uint8
        probs = self.bundle(model_id).predict_probs(imgs.astype(np.float32) / 255.0)
        preds = probs.argmax(axis=1)

        out = []
        for i, p in enumerate(pick):
            out.append({
                "image": image_to_b64(imgs[i]),
                "true": int(self.labels[p]),       # 注意用抽样索引 p，不是循环下标 i
                "pred": int(preds[i]),
                "confidence": float(probs[i, preds[i]]),
                "correct": bool(preds[i] == self.labels[p]),
                "index": int(p),
            })
        return out
