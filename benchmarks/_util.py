"""benchmarks 的公共工具。"""

import os
import time

import numpy as np
import scipy.io
import torch

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BENCH_DIR, "data")
DEFAULT_MTX = os.path.join(DATA_DIR, "Oregon-1.mtx")


def soak(fn, seconds=2.0):
    """在计时前持续跑 ``fn`` 若干秒，把 GPU 时钟拉到稳态。

    笔记本 GPU（以及很多桌面卡）从低时钟爬升要 1~2 秒的持续负载；只 warmup
    几十次（对 0.2 ms 的 kernel 也就是十几毫秒）完全不够——实测第一轮读数会比
    稳态慢 5~10 倍，看起来像"某个配置突然跳变"。所有正式基准都应该先 soak。
    """
    if seconds <= 0:
        return
    end = time.time() + seconds
    while time.time() < end:
        fn()
    torch.cuda.synchronize()


def bench_stats(fn, warmup=20, repeat=100, rounds=5, soak_seconds=0.0):
    """warmup 后分 ``rounds`` 轮计时（每轮 ``repeat`` 次），返回统计量。

    Args:
        fn: 无参可调用，跑一次被测操作。
        warmup: 计时前的预热次数。
        repeat: 每轮里的重复次数。
        rounds: 分几轮（用来算跨轮的离散度）。
        soak_seconds: >0 时先按秒数 soak 时钟（见 ``soak``）。

    Returns:
        dict，键为 ``mean`` / ``std`` / ``median`` / ``min`` / ``max``（单位 ms），
        外加 ``samples``（每轮的均值列表）。

    为什么同时给 mean 和 min：GPU 上单次读数会被功耗/温度/其它进程抬高，
    所以 ``min`` 最可复现；但 ``min`` 不代表典型表现，``mean ± std`` 更能反映
    稳态。本工程的惯例是**两者都报**，并在文档里写明用的是哪个。
    """
    if soak_seconds > 0:
        soak(fn, soak_seconds)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeat):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / repeat)

    arr = np.asarray(samples, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "samples": samples,
    }


def load_mtx(path=None):
    path = path or DEFAULT_MTX
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到矩阵文件 {path}")
    m = scipy.io.mmread(path).tocsr().astype(np.float32)
    return m, path
