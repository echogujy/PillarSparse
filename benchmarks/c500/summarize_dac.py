"""Validate the raw CSVs and generate latency and throughput tables."""

import ast
import csv
import statistics as stats
from collections import defaultdict
from pathlib import Path

root = Path.cwd()


def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


records = read("all.csv")
graphs = ["DD", "Yeast", "OVCAR-8H", "com-amazon", "roadNet-CA", "web-BerkStan"]
assert len(records) == 17 * len(graphs)
timings = defaultdict(dict)
pack = {}
info = {}
rows = []
for r in records:
    g, o, b = r["matrix"], r["op"], r["backend"]
    assert int(r["K"]) == 128 and g in graphs
    if r["status"] != "pass":
        print("excluded", g, o, b, r["status"], r["rel_l2"])
        assert not r["us"]
        continue
    t = ast.literal_eval(r["samples_us"])
    assert len(t) == 5 and stats.median(t) == float(r["us"]) and min(t) > 0
    assert float(r["rel_l2"]) <= 1e-5 and float(r["max_normalized"]) <= 1e-5
    assert b not in timings[g, o]
    timings[g, o][b] = float(r["us"]) / 1000
    if r["setup_ms"] and b.startswith("pillar"):
        pack[g, b] = float(r["setup_ms"])
    info[g] = int(r["nnz"])
    rows.append(
        [
            g,
            o,
            b,
            float(r["us"]) / 1000,
            2 * info[g] * 128 / float(r["us"]) / 1000,
            (max(t) - min(t)) / stats.median(t) * 100,
            float(r["rel_l2"]),
        ]
    )
with (root / "performance.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "matrix",
            "op",
            "backend",
            "median_ms",
            "effective_GFLOPs_per_s",
            "range_over_median_percent",
            "rel_l2",
        ]
    )
    w.writerows(rows)
doc = []


def emit(s=""):
    doc.append(s)


def row(*cells):
    emit(
        "| "
        + " | ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in cells)
        + " |"
    )


def header(*cells):
    row(*cells)
    row("---", *["---:"] * (len(cells) - 1))


emit("# 六张图的单次耗时与加速比")
emit()
emit("单位为 ms，取五轮中位数。K=128，FP32 输出。表中 8、16 指每个 PCSR 块的行数。")
for op in ["spmm", "sddmm"]:
    sp = op == "spmm"
    emit()
    emit("## " + ("SpMM" if sp else "SDDMM"))
    emit()
    if sp:
        header(
            "图",
            "mc 默认",
            "mc 最快配置",
            "mc 最快",
            "torch.mm",
            "Pillar 8",
            "Pillar 16",
            "16 对 mc 最快",
        )
        base = ["mc_default", "mc_best", "torch_mm", "pillar8"]
    else:
        header(
            "图",
            "mc 已转 FP32",
            "mc 含转换",
            "torch bmm",
            "torch sum",
            "Pillar 8",
            "Pillar 16",
            "16 对 torch 较快值",
        )
        base = ["mc_fp32", "mc_cast_fp32", "torch_best", "pillar8"]
    for g in graphs:
        d = timings[g, op]
        if sp:
            names = ["mc_default", "mc_csr1", "mc_csr2", "mc_csr3", "mc_col", "mc_bt"]
            k = min(names, key=d.__getitem__)
            d["mc_best"] = d[k]
            row(
                g,
                d["mc_default"],
                k,
                d[k],
                d["torch_mm"],
                d["pillar8"],
                d["pillar16"],
                f"{d[k] / d['pillar16']:.2f}×",
            )
        else:
            d["torch_best"] = min(d["torch_gather_sum"], d["torch_gather_bmm"])
            row(
                g,
                d["mc_fp32"],
                d["mc_cast_fp32"],
                d["torch_gather_bmm"],
                d["torch_gather_sum"],
                d["pillar8"],
                d["pillar16"],
                f"{d['torch_best'] / d['pillar16']:.2f}×",
            )
    emit()
    header("基线", "Pillar 16 几何平均加速比", "最小", "最大", "更快的组数")
    for b in base:
        ratios = [timings[g, op][b] / timings[g, op]["pillar16"] for g in graphs]
        row(
            b,
            f"{stats.geometric_mean(ratios):.2f}×",
            f"{min(ratios):.2f}×",
            f"{max(ratios):.2f}×",
            str(sum(a > 1 for a in ratios)) + "/6",
        )
    emit()
    header("实现", "最大相对 L2", "最大归一化绝对误差")
    for b in sorted(timings[graphs[0], op]):
        good = [
            r
            for r in records
            if r["backend"] == b and r["op"] == op and r["status"] == "pass"
        ]
        if not good:
            continue
        row(
            b,
            *[
                format(max(float(r[k]) for r in good), ".3g")
                for k in ("rel_l2", "max_normalized")
            ],
        )
emit()
emit("## 从 GPU CSR 生成 PCSR 的开销")
emit()
emit("转换后可复用。单次总耗时是转换与稳态两项中位数之和的估计，不包含 CSR 输出重排。")
emit()
header(
    "图",
    "转换 8",
    "转换 16",
    "转换 16 + SpMM",
    "转换 16 + SDDMM",
    "转换 16 + 两算子各一次",
)
for g in graphs:
    c = pack[g, "pillar16"]
    sp = timings[g, "spmm"]["pillar16"]
    sd = timings[g, "sddmm"]["pillar16"]
    row(g, pack[g, "pillar8"], c, c + sp, c + sd, c + sp + sd)
if (root / "single.csv").exists():
    second = read("single.csv")
    assert len(second) == 36
    emit()
    emit("## SpMM 单次同步复测")
    emit()
    emit(
        "每格为 Event 时间 / 同步墙钟时间，均以 ms 为单位。mc FP32 使用已提前转换的输入。"
    )
    emit()
    header(
        "图", "mc 默认", "mc 列主序", "mc 预转置", "torch.mm", "Pillar 16", "mc FP32"
    )
    for g in graphs:
        cells = []
        for b in ("mc_default", "mc_col", "mc_bt", "torch_mm", "pillar16", "mc_fp32"):
            (r,) = [r for r in second if r["matrix"] == g and r["backend"] == b]
            assert float(r["max_normalized"]) <= 1e-5
            ev, wall = [
                stats.median(ast.literal_eval(r[k])) for k in ["events", "wall"]
            ]
            assert ev == float(r["event_ms"]) and wall == float(r["wall_ms"])
            cells.append(f"{ev:.3f} / {wall:.3f}")
        row(g, *cells)
    emit()
    header("单次同步墙钟比较", "16 行几何平均加速比", "最小", "最大")
    for k in ["mc_col", "mc_default", "torch_mm"]:
        lat = {(r["matrix"], r["backend"]): float(r["wall_ms"]) for r in second}
        ratios = [lat[g, k] / lat[g, "pillar16"] for g in graphs]
        row(
            k,
            f"{stats.geometric_mean(ratios):.2f}×",
            f"{min(ratios):.2f}×",
            f"{max(ratios):.2f}×",
        )
emit()
emit("## 估算每次都需要重新打包时的加速比")
emit()
header("算子", "基线", "16 行几何平均加速比", "最小", "最大")
for op, key in [("spmm", "mc_best"), ("sddmm", "torch_best")]:
    ratios = [
        timings[g, op][key] / (pack[g, "pillar16"] + timings[g, op]["pillar16"])
        for g in graphs
    ]
    row(
        op,
        key,
        f"{stats.geometric_mean(ratios):.2f}×",
        f"{min(ratios):.2f}×",
        f"{max(ratios):.2f}×",
    )
(root / "tables.md").write_text("\n".join(doc) + "\n")
