# MLU590-M9D 上的 PillarSparse BF16 初测

[六图厂商稀疏库与 PyTorch 对照表](benchmarks/results/sparse-baselines/README.md) 包含转换成本和最少调用次数。

[三卡同一批六图的详细报告](benchmarks/results/kernel-convert-0b4de6e/README.md) 包含 CSR 转换、SpMM、SDDMM、含转换的单次耗时及矩阵复用分析。

后续实验见[三卡 Grouped PCSR SpMM 对照](benchmarks/results/grouped-spmm-20261215/README.md)，含自动调度、显式分组及六图逐轮数据。

2026-12-15，单卡。使用 [Triton 开发版 00be3ba](https://github.com/echogujy/PillarSparse/tree/00be3ba0ec52699770a67d757711c0cd932a4e03) 加本轮实验补丁。保持 SpMM、SDDMM 与位图编码的 Triton 内核源码不变，在 Python 调用层适配 MLU。

**六张图、两种行高的 12 组转换和 24 组算子均通过校验。** 本轮以 K=128 的单次同步墙钟计时，所有耗时单位为 ms。各图耗时比取等权几何平均。16 行配置下 SpMM 和 SDDMM 的耗时仍为 PyTorch 逐边实现的 9.46 倍和 9.48 倍。

## 稳态算子

| 图 | SpMM 8 | SpMM 16 | torch 逐边聚合 | SDDMM 8 | SDDMM 16 | torch 逐边点积 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DD | 49.901 | 39.950 | 4.316 | 52.950 | 34.468 | 4.201 |
| Yeast | 229.065 | 120.824 | 12.082 | 205.836 | 126.388 | 9.008 |
| OVCAR-8H | 248.416 | 153.716 | 13.097 | 224.005 | 144.110 | 9.769 |
| com-amazon | 72.773 | 58.403 | 4.839 | 54.207 | 32.390 | 4.860 |
| roadNet-CA | 264.624 | 192.400 | 16.699 | 258.614 | 177.176 | 13.696 |
| web-BerkStan | 130.377 | 86.481 | 18.180 | 134.269 | 94.314 | 18.966 |

| 算子 | 8 行耗时 / 16 行耗时 | 16 行耗时 / torch 逐边耗时 | 16 行快于 torch 的图数 | 16 行最大相对 L2 | 16 行最大归一化绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| spmm | 1.47× | 9.46× | 0/6 | 2.29e-09 | 4.12e-08 |
| sddmm | 1.54× | 9.48× | 0/6 | 4.79e-08 | 1.02e-07 |

## GPU CSR → BF16 PCSR

| 图 | 8 行 | 16 行 |
| --- | ---: | ---: |
| DD | 889.14 | 809.08 |
| Yeast | 2544.58 | 2420.77 |
| OVCAR-8H | 2696.28 | 2583.76 |
| com-amazon | 931.20 | 809.15 |
| roadNet-CA | 3495.94 | 3339.13 |
| web-BerkStan | 2795.47 | 2520.44 |

包括 MLU 上已有 FP32 CSR 三数组的结构转换和 BF16 权值转换。独立用 NumPy 重建两列块偏移、列号、位图和块内偏移，逐项核对全部元数据和单位权重。每种配置预热一次，再同步测五次取中位数。静态图可缓存 PCSR。

DD 16 行配置的独立分段复测使用逐段同步，每段取四次中位数。此处包含追踪和同步开销，不能直接相加代替整段时间。

| 阶段 | ms |
| --- | ---: |
| ptr | 0.332 |
| expand_blocks | 281.082 |
| key | 0.287 |
| stable_sort | 0.839 |
| expand_rows | 540.590 |
| gather | 0.561 |
| dedup | 0.342 |
| cols | 0.303 |
| prefix | 0.311 |
| encode | 5.969 |
| end | 0.174 |

### 替换 repeat_interleave 的独立实验

首次测试中，DD 的两次 repeat_interleave 分段合计约 822 ms。两种替代实现均只展开一次行号，再按行高整除和取余。scan 对 CSR 每行的起点做整数 index_add_ 并求前缀和，search 在行结束偏移上用 searchsorted(right=True) 查找每个非零元所在行。两种实现均保留稳定排序和 Triton 元数据编码。

| 图 | scan 16 | search 16 | scan 8 | search 8 |
| --- | ---: | ---: | ---: | ---: |
| DD | 13.02 | 13.62 | 12.73 | 13.05 |
| Yeast | 30.31 | 30.14 | 29.92 | 29.73 |
| OVCAR-8H | 33.47 | 33.17 | 33.13 | 32.60 |
| com-amazon | 15.44 | 16.69 | 15.24 | 15.65 |
| roadNet-CA | 46.06 | 46.12 | 45.72 | 45.64 |
| web-BerkStan | 66.32 | 68.11 | 60.29 | 61.98 |

| 行高 | 原版耗时 / scan | 原版耗时 / search |
| --- | ---: | ---: |
| 16 | 61.73× | 60.34× |
| 8 | 68.65× | 68.03× |

每种实现预热后同步计时五次，取中位数，在预热后和最后一次逐项对照原版块偏移、元数据和 BF16 值。两种实现各 12 组全部相同。表中比值使用前一轮原版中位数，未交错测量。该项只影响转换成本，未重新测量复用 PCSR 后的算子延迟。

## 测试口径

- MLU590-M9D 80 GiB，驱动 6.5.42，CNRT 7.7.2，CNNL 2.2.14，PyTorch 2.11.0+cpu，torch_mlu 1.33.1+torch2.11.0，Triton 3.4.0+mlu2.1.1，运行目标 mlu / 592。显式导入 torch_mlu，单卡可见。
- 使用 [下载脚本](https://github.com/echogujy/PillarSparse/blob/00be3ba0ec52699770a67d757711c0cd932a4e03/benchmarks/fetch_dac2026.py) 对应的六张图，按 SHA-256 核对 CSR。单位权重，每图重置 NumPy 随机种子 42，生成标准正态特征并舍入到 BF16。PillarSparse 用 BF16 输入和权值，FP32 累加及输出。SpMM 分块列数 32、特征分块 128、4 warps，普通 SDDMM 分别为 32、64、1 warp，结果保留 PCSR 顺序。
- 计时前和计时后再次调用，以已量化的输入在 CPU 上进行 FP64 全量参考计算。相对 L2、最大绝对误差除以参考最大绝对值均要求不超过 1e-5。JIT、主机传输、结构准备与输出重排均未计入算子耗时。预热后随机打乱执行顺序，每轮每种实现调用一次，前后同步，取五轮中位数。与 C500 连续多次调用的 Event 主表计时口径不同。
- 这套 torch_mlu 在小矩阵探测中无法用 SparseCsrmlu 执行 BF16 的 torch.mm 配 FP32 输出或 sampled_addmm 配 FP32 mask。PyTorch 对照预存行列索引，SpMM 用 index_select 取特征、升至 FP32 乘权并 index_add_，SDDMM 取两组特征后升至 FP32 相乘求和。包含中间张量分配，尚未测试厂商原生稀疏库。
- 直接传 CSR 行指针、列号、权值给 csr_to_pcsr，避开此环境的 crow_indices() 错误。MLU 的 grid.x 乘 num_warps 上限为 65535，DD 16 行原始调用要求 83732。按不超过 floor(65532 / num_warps) 个行块拆分调用，保持 PCSR 全局偏移，分批开销已计入。

## 原始记录

[六图逐轮计时与精度](benchmarks/results/mlu590-20261215/run.csv) · [转换方法逐轮对照](benchmarks/results/mlu590-20261215/ab.csv)

第一份表中的 `pack` 行按结构和值精确匹配校验，误差列填 0。第二份表的 `scan` 和 `search` 使用相同的六张图，计时单位均为毫秒。
