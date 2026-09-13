# -*- coding: utf-8 -*-
"""AIproject03 一键启动器（同 AIproject02 模式）。

流程：
    1. 检查 Python >= 3.12
    2. 无 .venv 则创建（含 pip 可用性校验 + 防用户级 pip.ini target 坑）
    3. 安装 requirements.txt（已装则秒过）
    4. 启动 Uvicorn 并等待健康检查通过

环境变量：MNIST_HOST（默认 127.0.0.1）、MNIST_PORT（默认 8010）
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
import venv
from pathlib import Path

BASE = Path(__file__).resolve().parent
VENV_DIR = BASE / ".venv"
HOST = os.environ.get("MNIST_HOST", "127.0.0.1")
PORT = int(os.environ.get("MNIST_PORT", "8010"))

PY_EXE = VENV_DIR / "Scripts" / "python.exe" if os.name == "nt" else VENV_DIR / "bin" / "python"


def fail(msg: str) -> None:
    print(f"[FATAL] {msg}", flush=True)
    sys.exit(1)


def ensure_venv() -> None:
    if PY_EXE.exists():
        print(f"[venv] 复用已有虚拟环境 {VENV_DIR}")
        return

    print("[venv] 创建虚拟环境 .venv ...")
    builder = venv.EnvBuilder(with_pip=True, clear=False)
    builder.create(str(VENV_DIR))

    # 防半残 venv（磁盘满 / 杀毒软件拦截 ensurepip 都会造成 pip 缺失）
    if not PY_EXE.exists():
        fail("venv 创建失败：未找到 python.exe，请检查磁盘与杀毒软件后重试")
    pip_exe = VENV_DIR / "Scripts" / "pip.exe"
    if not pip_exe.exists():
        fail("venv 创建不完整：pip.exe 缺失。请删除 .venv 目录后重新运行 start.py")

    # 防坑：用户级 pip.ini 若设了 target，会把包装到 venv 外面。
    # venv 内 site 级 pip.ini 优先级更高，把 target 置空。
    pip_ini = VENV_DIR / "pip.ini"
    if os.name == "nt" and not pip_ini.exists():
        pip_ini.write_text("[global]\ntarget =\n", encoding="ascii")
        print("[venv] 已写入 .venv/pip.ini（target 置空，防用户级 pip 配置干扰）")


def install_deps() -> None:
    marker = VENV_DIR / ".deps-ok"
    if marker.exists():
        print("[deps] 依赖已安装（.deps-ok 标记存在，跳过）")
        return
    print("[deps] 安装依赖 requirements.txt（首次需要下载 torch 约 124 MB）...")
    r = subprocess.run([str(PY_EXE), "-m", "pip", "install", "-r", str(BASE / "requirements.txt")])
    if r.returncode != 0:
        fail("依赖安装失败。请检查网络；torch 慢可换 CPU 源："
             "pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu")
    marker.write_text("ok\n", encoding="ascii")


def wait_health(seconds: int = 60) -> bool:
    url = f"http://{HOST}:{PORT}/"
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.8)
    return False


def main() -> None:
    print("=" * 66)
    print("AIproject03 - 第 04 次课 MNIST 作业 Web 融合版")
    print("=" * 66)
    if sys.version_info < (3, 12):
        fail(f"需要 Python >= 3.12，当前 {sys.version.split()[0]}")

    ensure_venv()
    install_deps()

    print(f"[run] 启动 Uvicorn: http://{HOST}:{PORT}  (Ctrl+C 停止)")
    proc = subprocess.Popen(
        [str(PY_EXE), "-m", "uvicorn", "app:app", "--host", HOST, "--port", str(PORT)],
        cwd=str(BASE),
    )
    if wait_health():
        print(f"[ok ] 服务就绪：  作业1 MLP  http://{HOST}:{PORT}/")
        print(f"[ok ]             作业2 CNN  http://{HOST}:{PORT}/cnn")
    else:
        print("[warn] 健康检查未通过（服务可能仍在启动），请稍后手动打开上面的地址")
    try:
        proc.wait()
    except KeyboardInterrupt:
        print("\n[exit] 收到 Ctrl+C，正在停止服务 ...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
