# AIproject03 —— AI 课程作业融合版（第 03+04 次课）

把三次作业融合进一个 FastAPI Web 应用，四页顶部按钮互相跳转：

| 路由 | 页面 | 内容 |
|---|---|---|
| `/` | 第 03 次课 · 深度学习（主页） | Titanic PyTorch MLP：训练曲线 / 指标 / 单乘客预测 |
| `/ml` | 第 03 次课 · 机器学习 | Titanic 四个传统模型（Logistic / SVM / DT / RF）：双语图表 / 指标表 / 预测表单 |
| `/mnist` | 第 04 次课 · 作业1 | MNIST 全连接网络 MLP：训练产物 / 手写画板 / 测试集样本 |
| `/mnist-cnn` | 第 04 次课 · 作业2 | MNIST 卷积网络 CNN：同上，换 CNN 模型 |

> Titanic 部分（`titanic/` 包、两个模板、产物）复制自 AIproject02 原样使用；
> MNIST 权重复制自 AIproject03_mnist 的训练产物 `artifacts/hw1|hw2`，**Web 只推理不重训**。

## 快速启动

```
cd D:\homework\AIproject03
start.bat          # 首次自动建 .venv 并装依赖，然后启动
# 或手动：.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8010
```

浏览器打开 `http://127.0.0.1:8010`。

## 接口一览

- Titanic：`/api/summary`、`/api/predict(ions)`、`/api/dl/summary`、`/api/dl/predict(ions)`、`/api/health`
- MNIST：`POST /api/mnist/predict/{hw1|hw2}`（body `{"pixels": [28][28], 0~1}`）、`GET /api/mnist/samples/{hw1|hw2}?n=8`
- 冒烟测试：`.venv\Scripts\python smoke_test.py`

## 数据划分口径（两个 MNIST 作业一致，与课件同构）

**训练 ： 测试 = 8:2**（从官方训练集切，不用官方测试包）；需要验证集时再从剩余里 8:2 切。
MNIST 60000 → test 12000 → val 9600 / train 38400；Titanic 891 → test 179 → val 143 / train 569。
全流程 seed / stratify / DataLoader generator 固定，可复现（连跑两次产物逐字节相同）。

## 实测成绩

| 作业 | 模型 | 测试集准确率 |
|---|---|---|
| 第 03 次课 | Logistic / SVM / DT / RF | 0.8045 / 0.8045 / 0.7654 / 0.8101 |
| 第 03 次课 | Titanic PyTorch MLP | 0.8156 |
| 第 04 次课 · 作业1 | MNIST MLP | 0.9773 |
| 第 04 次课 · 作业2 | MNIST CNN | 0.9869 |

## 目录结构

```
AIproject03/
├── app.py               # 融合版 FastAPI（四页路由 + 全部 API）
├── titanic/             # 第 03 次课业务包（复制自 AIproject02）
├── mnist/               # 第 04 次课业务包（models.py / dataset.py / inference.py）
├── templates/           # index.html / deep.html（Titanic）+ mlp.html / cnn.html（MNIST）
├── static/              # style.css / app.js（MNIST 画板与样本）
├── artifacts/           # MNIST 训练产物（权重/图/指标，clone 即用，只推理）
├── data/titanic.csv     # Titanic 数据（MNIST 原始数据不入库，首次运行自动下载）
├── outputs/ models/     # Titanic 训练产物（不入库，跑 python -m titanic.train 再生）
├── start.py / start.bat # 一键启动（自动建 venv、装依赖）
└── smoke_test.py        # 冒烟测试
```

## 相关项目

- `AIproject01`：第 02 次课 Titanic 传统 ML（保持原样）
- `AIproject02`：第 03 次课 Titanic ML + 深度学习 Web（本项目的 Titanic 来源）
- `AIproject03_mnist`：第 04 次课 MNIST 独立训练项目（本目录 MNIST 权重与训练脚本来源，见其 `HANDOFF.md`）
