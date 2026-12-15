# PillarSparse 的 Triton 拓展

首批跨架构验证覆盖论文的两个前向算子，SpMM 和带权 SDDMM。它们复用同一份 PCSR 以及同一套位图解码。`spmv`、`softmax` 和 `log_softmax` 也沿用该格式。这个分支的开发、数据兼容性测试和基准都在 PillarSparse 仓库中完成。

## SpMM 的操作数顺序

论文的 SM90 内核用 swapAB 在寄存器中计算 `(A @ Y)ᵀ = Yᵀ @ Aᵀ`。`m16n8k4` 的左操作数有 16×4 个元素，右操作数有 4×8 个元素。把稀疏块放在右侧，每条指令只需从 PCSR 解码一个 8 行 × 4 个 pillar 的块，共 32 个元素位置。16 个特征分量落在指令的 M 维，结果直接写回 `A @ Y` 对应的行列。[原生 SpMM 的 MMA 调用与写回](../pillar_sparse/csrc/spmm_kernels_m16n8k4.cuh)

Triton 通用 SpMM 直接计算 `tl.dot(sp, dn, acc)`。`sp` 的两个维度是行和 pillar，`dn` 按相同的 pillar 列号读取稠密特征行。同一份内核表达式用于 NVIDIA 和 AMD，具体矩阵指令由后端选择。Triton 专用矩阵优先评估 16 行 PCSR，以利用计算行并复用相邻行共有的稠密特征。与原生 SM90 共用 8 行 PCSR 时，Triton 仍采用相同的操作数顺序。下文的 8 行与 16 行对照衡量的是这条直接乘法路径上的行高收益。[Triton SpMM 实现](../pillar_sparse/triton/kernels.py)

## 存储与精度

设存储行高为 `R`。每个行块保存起始 pillar 和 value 的两个游标，最后一行保存总数。每个 pillar 保存列号和一个 32 位编码字，高 `R` 位记录块内哪些行有值，低 `32-R` 位记录 pillar 在本块的 value 起始偏移。当前行之前的置位数给出其值在 pillar 内的序号。Triton 的 tile 可以补齐，解码和写回始终使用矩阵的存储行高。Triton 和 SciPy 转换器会合并重复坐标的权值并检查块内偏移能否表示。

前向计算支持 FP16、BF16、FP32 稠密输入，默认 FP32 累加。SpMM 默认输出 FP32，SDDMM 默认输出第一项稠密输入的 dtype，可指定 `out_dtype=torch.float32`。FP32 点积在 CUDA 路径默认取 `tf32x3`，在 HIP 路径默认取 `ieee`。带权 SDDMM 在写回 PCSR values 前乘以原稀疏权值。

在 SM89 上，`spmm(a, y)` 对 8 行 PCSR、特征宽度 256 的 FP32 计算默认使用 `(block_cols, block_dim, num_warps) = (16, 128, 4)`。这条规则适用于 FP32 权值、稠密输入、累加和输出，以及默认的 `tf32x3` 点积。通用内核的其他场景省略 `block_cols` 时取 32，包括单独调整 `block_dim` 或 `num_warps` 的情形。可用 `spmm(a, y, block_cols=32)` 复现原配置。

PyTorch 转换的 `backend="auto"` 在 CPU 上使用 SciPy，在带 Triton 的 GPU 安装中使用 Triton。在仅装有原生扩展的 GPU 环境中可以调用原生转换器。显式 `backend="native"` 选择论文实现，`"torch"` 使用 GPU 上的 torch scatter 编码，`"scipy"` 在 CPU 构造结果。原版 raw CUDA API 使用 8 行编码及 int32 行块游标。

## 分组 SpMM

`pillar_sparse.triton.spmm` 复用 PCSR 的三个数组。每个 program 合并 G 个相邻行块，
根据块结束游标确定每个 pillar 的归属。列号直接取自 metadata，行号由块号和位图恢复。
先在 16 行内解码权值，再在其他行块的位置补零。G=1 编译时省去归属计算和补零。
G 增大可减少 program 数量，也会增加补零计算和片上存储需求。

- `spmm(a, y)` 在 MLU590 的适用输入上选 G=8、C=256、1 warp。其他设备保留原来的默认路径。
- `spmm(a, y, group_size=0)` 强制通用内核。原有的显式 `block_cols` 或 `num_warps` 调优调用也保留原路径。
- `spmm(a, y, group_size=2, block_cols=32)` 选择分组内核。G 可取 1、2、4、8，显式分组时 C 默认 32，MLU 默认 1 warp，其他设备 4 warps。显式选择过大的 tile 可能超出硬件资源限制。
- 分组要求 16 行 PCSR、int32 游标、uint32 metadata、BF16 权值和特征、特征宽度与 block_dim 均为 128、FP32 累加和连续 FP32 输出。每个张量小于 2 GiB。显式分组遇到不匹配的输入会报错，自动模式回退到通用内核。
- 分组针对有限数值的前向计算，所有稀疏权值都参与读取。MLU 和 MUSA 的适配范围为原始 CSR 数组转换及 SpMM。导入对应的 `torch_mlu` 或 `torch_musa` 注册设备后，可绕过对原生稀疏张量接口的依赖。

```python
from pillar_sparse.triton import PillarCSRMatrix, csr_to_pcsr, spmm

# rp, ci, v 是 CSR 行指针、列号和 FP32 权值。y 是设备上的 BF16 特征。
off, meta, val, _ = csr_to_pcsr(rp, ci, v, m, n, block_rows=16, device=y.device)
a = PillarCSRMatrix(shape=(m, n), nnz=val.numel(), block_rows=16,
                    pcsr_block_offsets=off, pcsr_pillar_metadata=meta,
                    pcsr_values=val.bfloat16())
z = spmm(a, y)
```

在仓库根目录选择一张可见卡。将 DEVICE 设为 cuda、mlu 或 musa，将 DATA 指向
`fetch_dac2026.py` 准备的含 manifest.csv 的目录。测试使用 6 张图和 7 轮随机顺序的单次同步计时，
输出文件需为新路径。可用 `--graphs DD` 缩小范围，或用 `--defaults-only` 只对比通用内核和自动选择。

```bash
PYTHONPATH=. PILLAR_TEST_DEVICE="$DEVICE" python tests/test_grouped_spmm.py
PYTHONPATH=. python benchmarks/bench_grouped_spmm.py --device "$DEVICE" --data "$DATA" --output scan.jsonl
```

## 正确性与测量

`python -m pytest -q` 会按可用后端运行测试。8 行和 16 行的位图样例直接给出期望的编码字。真实矩阵测试读取仓库内的 `tests/1138_bus/pcsr8-9690ab5.pt`，该文件由原版提交 `9690ab5` 的 SciPy 转换器生成。测试将三组 PCSR 张量与新转换器逐项比较，并用 FP64 参考值检查两个前向算子。

```bash
python benchmarks/bench_pillarsparse.py --features 256 --block-rows 8
python benchmarks/bench_pillarsparse.py benchmarks/data/Oregon-1.mtx --block-rows 16
python benchmarks/bench_ops.py
python benchmarks/fetch_matrices.py --list
python tools/compile_smoke.py gfx942
```

主基准在计时前验证数值，预热后取五轮均值的中位数。SpMM 基线为 PyTorch CSR 乘法，带权 SDDMM 基线为 `sampled_addmm(beta=0)` 后逐项乘 CSR values。一次性 GPU 转换单独计时。附加矩阵下载到 `benchmarks/data/extra/`。离线编译使用 Triton 3.4；HIP 链接器的路径可用 `TRITON_HIP_LLD_PATH` 指定。

下面是迁入本仓库前在 SM89 上的一组前向测量。特征宽度 256，FP32 输入、累加和输出，单位为 ms。

| 矩阵 | 存储行高 | nnz / pillar | SpMM，PCSR / torch | 带权 SDDMM，PCSR / torch |
|---|---:|---:|---:|---:|
| Oregon-1 | 8 | 1.13 | 0.484 / 0.386 | 0.472 / 1.018 |
| Oregon-1 | 16 | 1.21 | 0.360 / 0.387 | 0.495 / 0.996 |
| HB/bcsstk16 | 16 | 6.63 | 0.246 / 0.408 | 0.235 / 0.573 |

## SM89 实机复测（2026-12-14）

算子基线为 `feat/triton-backend` 的 `319da59`。PyTorch 只枚举到一张 RTX 500 Ada Generation Laptop GPU（SM89，16 个 SM，4094 MiB）。环境为 WSL、NVIDIA 驱动 596.71、Python 3.10.18、PyTorch 2.8.0+cu128 和 Triton 3.4.0。41 项回归通过，11 项因需要原生 SM90 算子或原生转换扩展而跳过。SM90、gfx942 和 gfx1100 的实机验证仍待进行。

### 复现

从仓库根目录在上述 PyTorch/Triton 环境中运行。本机可用 `source ~/miniconda3/bin/activate torch28` 激活环境。Oregon-1 随仓库提供，有限元输入取自 SuiteSparse 的 HB/bcsstk16。本轮使用的本地缓存与以下下载文件的 SHA-256 一致。

```bash
python -m pip install -e '.[test]'
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
python -m pytest -q
mkdir -p benchmarks/data/extra
curl -fsSL https://sparse.tamu.edu/MM/HB/bcsstk16.tar.gz | \
  tar -xzO bcsstk16/bcsstk16.mtx > benchmarks/data/extra/HB_bcsstk16.mtx
sha256sum benchmarks/data/Oregon-1.mtx benchmarks/data/extra/HB_bcsstk16.mtx
# d735df7afebf9a0c5b060d9c97a4dcf247eafc40595bdff5b740d1a532fd8aaf  Oregon-1
# d785b1c02603f206d07f0c82534179abc01b134aa35e0e6c00db839502930a71  HB/bcsstk16

for m in benchmarks/data/Oregon-1.mtx benchmarks/data/extra/HB_bcsstk16.mtx; do
  python benchmarks/bench_pillarsparse.py "$m" --features 256 --block-rows 8 --spmm-config 32 128 4
  python benchmarks/bench_pillarsparse.py "$m" --features 256 --block-rows 16
  python benchmarks/bench_pillarsparse.py "$m" --features 64  --block-rows 8
  for k in 256 64; do
    python benchmarks/bench_pillarsparse.py "$m" --features "$k" --block-rows 8 --sweep-spmm
  done
done
```

### 调整前的默认配置（SpMM 每批处理 32 个 pillar）

使用矩阵原权值和同一份 FP32 稠密输入（种子 0），两端均按 FP32 累加、输出。Triton 请求 CUDA 默认的 `tf32x3` 点积，PyTorch 使用默认的 `highest` 设置。带权 SDDMM 的 PyTorch 参考先计算采样点积再乘 CSR 权值，在校验时重排到 PCSR values 顺序。CSR→PCSR 从已在 GPU 的 CSR 开始，预热编码器后同步计一次墙钟时间。两项算子复用 PCSR，预热后用 CUDA event 计五轮、每轮 60 次，取轮均值的中位数。表中单位均为 ms，算子两列内依次为 Triton PCSR 与 PyTorch CSR。

| 矩阵 | 特征宽度 | 存储行高 | nnz / pillar | CSR→PCSR | SpMM | 带权 SDDMM |
|---|---:|---:|---:|---:|---:|---:|
| Oregon-1 | 256 | 8 | 1.13 | 2.52 | 0.4940 / 0.3829 | 0.4808 / 0.9374 |
| Oregon-1 | 256 | 16 | 1.21 | 2.76 | 0.3720 / 0.3832 | 0.4849 / 0.9727 |
| HB/bcsstk16 | 256 | 8 | 4.44 | 2.94 | 0.3790 / 0.4083 | 0.3375 / 0.5571 |
| HB/bcsstk16 | 256 | 16 | 6.63 | 3.39 | 0.2483 / 0.4166 | 0.2378 / 0.5771 |
| Oregon-1 | 64 | 8 | 1.13 | 5.15 | 0.2094 / 0.0824 | 0.1554 / 0.2231 |
| HB/bcsstk16 | 64 | 8 | 4.44 | 3.14 | 0.1883 / 0.1621 | 0.1310 / 0.2358 |

Oregon-1 为 11,492 × 11,492、46,818 个非零，HB/bcsstk16 为 4,884 × 4,884、290,378 个非零。六组配置均在计时前通过数值检查。以 `max(abs(结果 − 参考)) / max(abs(参考))` 衡量，两项算子的误差上界分别为 4.74 × 10⁻⁷ 和 4.60 × 10⁻⁷。

以 Oregon-1 的 8 行、宽度 256 为例，带权 SDDMM 每次节省 0.4566 ms，按本次 2.52 ms 的转换耗时估算，复用约 6 次可收回转换成本。

### SpMM 的 pillar 分块开销

在 8 行 PCSR 上扫描 `block_cols ∈ {16, 32, 64}`、`block_dim ∈ {32, 64, 128}`、`num_warps ∈ {4, 8}`。两种特征宽度、两个矩阵共 72 组，各组先用同一输入和 CSR 结果做数值校验。下表在宽度 256 时固定 `block_dim=128`、`num_warps=4`，只改变每次循环处理的 pillar 数。[完整扫描结果（CSV）](../benchmarks/results/sm89-spmm-2026-12-14.csv)

| 矩阵 | 每个行块的 pillar 数（中位 / 最大） | block_cols=16 (ms) | block_cols=32 (ms) | block_cols=64 (ms) |
|---|---:|---:|---:|---:|
| Oregon-1 | 13 / 2,836 | 0.3872 | 0.5107 | 0.7286 |
| HB/bcsstk16 | 108 / 162 | 0.3000 | 0.3799 | 0.4526 |

每个线程块负责一个行块的一段输出特征。SpMM 按 `block_cols` 分批读取 pillar 对应的稠密行，最后一批用掩码读入，点积仍按完整 tile 计算。Oregon-1 有 923 / 1,437 个行块至多含 16 个 pillar。对每个特征 tile，把所有行块补齐后的 pillar 槽位相加，32 列配置需要 67,008 个槽位容纳 41,361 个 pillar。改用 16 列后只需 50,400 个槽位，填充率由 61.7% 升至 82.1%，耗时下降 24%。HB/bcsstk16 同样改动后，槽位从 75,328 减到 69,920，耗时下降 21%。这给出了可优化的分块开销。Nsight Compute 在本机返回 `ERR_NVGPUCTRPERM`，无法从硬件计数器分解补齐、访存和寄存器占用各自的贡献。

为检查计时顺序的影响，在同一份 PCSR 上以 32、16、16、32 的顺序重复测量。宽度 256 时，Oregon-1 依次为 0.4609、0.3530、0.3467、0.4602 ms，HB/bcsstk16 为 0.3550、0.2837、0.2801、0.3507 ms。绝对耗时有波动，两个顺序下 16 列都更快。

```bash
for m in benchmarks/data/Oregon-1.mtx benchmarks/data/extra/HB_bcsstk16.mtx; do
  python benchmarks/bench_pillarsparse.py "$m" --features 256 --block-rows 8 \
    --spmm-config 32 128 4 --spmm-config 16 128 4 \
    --spmm-config 16 128 4 --spmm-config 32 128 4
done
```

宽度 64 时，Oregon-1 在 18 组中最快为 0.1693 ms（16、64、4），同次 PyTorch CSR 为 0.0806 ms。8 行 Oregon-1 每次读入一段稠密特征平均只服务 1.13 个非零，HB/bcsstk16 可服务 4.44 个。针对窄特征图，可测试短行块直接累加有效非零的路径，再用可读硬件计数器的设备检查稠密行读取和缓存命中率。

### 新默认配置的实机验证

在同一台 SM89 上调用 `spmm(a, y)`，使用 8 行 PCSR、特征宽度 256 和默认 FP32 精度。主基准第一行记录默认调用，`--spmm-config 32 128 4` 追加旧配置对照。下面的时间均为复用 PCSR 后的 SpMM 中位数。

| 矩阵 | 默认调用 (ms) | 显式 32 列 (ms) | PyTorch CSR (ms) |
|---|---:|---:|---:|
| Oregon-1 | 0.3858 | 0.4764 | 0.3843 |
| HB/bcsstk16 | 0.3004 | 0.3610 | 0.4191 |
| SNAP/p2p-Gnutella31 | 1.8476 | 2.2187 | 1.9145 |
| HB/bcsstk17 | 0.6155 | 0.7516 | 0.9750 |

四张矩阵均通过对 PyTorch CSR 的数值校验。另在每张矩阵上按旧配置、默认、默认、旧配置的顺序复测，两次默认调用均快于两次旧配置。加入配置选择回归后，测试结果为 42 项通过、11 项原生扩展相关测试跳过。可在仓库根目录运行以下对照，附加矩阵可由 `benchmarks/fetch_matrices.py` 获取。

```bash
for m in benchmarks/data/Oregon-1.mtx benchmarks/data/extra/{HB_bcsstk16,SNAP_p2p-Gnutella31,HB_bcsstk17}.mtx; do
  python benchmarks/bench_pillarsparse.py "$m" --features 256 --block-rows 8 \
    --spmm-config 32 128 4 --spmm-config 16 128 4
done
```

### 同一计算配置下的 8 行与 16 行 PCSR

在 SM89 上，SpMM 的 `block_rows` 决定每个位图编码多少行，`block_cols` 决定每次点积沿归约轴处理多少个 pillar。取 `block_cols=16, block_dim=128` 时，两种存储行高的 Triton IR 都是 `[16,16] @ [16,128] → [16,128]`。从两份 FP32、`tf32x3` 的 cubin 反汇编得到的矩阵指令都是 `HMMA.1688.F32.TF32`，对应 PTX 的 `m16n8k8`。8 行 PCSR 的后 8 个计算行补零。16 行 PCSR 可用全部 16 个计算行，相邻两个 8 行块共有的列也能合并成一个 pillar。[NVIDIA PTX MMA 指令说明](https://docs.nvidia.com/cuda/archive/12.0.0/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

两种布局用同一份 CSR、权值和稠密输入，按 8、16、16、8 的顺序测量，每次取五轮计时的中位数，再对同一行高的两次结果取中位数。SpMM 在宽度 64 和 256 分别固定 `(block_cols, block_dim, num_warps)` 为 `(16,64,4)` 和 `(16,128,4)`。带权 SDDMM 固定为 `(32,64,4)`，每个布局都按自己的 values 顺序对照同一份加权参考。表中每格为 8 行 / 16 行，单位 ms。转换列为预热后五次独立 CSR→PCSR 的同步墙钟中位数，其余列为复用 PCSR 的算子时间。

| 矩阵 | CSR→PCSR | SpMM，宽 64 | SpMM，宽 256 | 带权 SDDMM，宽 64 | 带权 SDDMM，宽 256 |
|---|---:|---:|---:|---:|---:|
| Oregon-1 | 2.63 / 2.53 | 0.1327 / 0.1218 | 0.3719 / 0.3467 | 0.1855 / 0.1618 | 0.4818 / 0.4888 |
| SNAP/p2p-Gnutella31 | 2.54 / 2.45 | 0.4453 / 0.3391 | 1.6063 / 1.4973 | 0.6042 / 0.5066 | 1.4760 / 1.6618 |
| HB/bcsstk16 | 2.97 / 3.11 | 0.0984 / 0.0804 | 0.2979 / 0.2014 | 0.1342 / 0.0989 | 0.3180 / 0.2262 |
| HB/bcsstk17 | 2.85 / 3.22 | 0.1438 / 0.1093 | 0.5648 / 0.4010 | 0.2097 / 0.1564 | 0.6481 / 0.4638 |

可以用主基准复测两种行高。SpMM 读取输出中显式配置的计时行，带权 SDDMM 读取 `weighted SDDMM` 行。

```bash
for r in 8 16 16 8; do
  python benchmarks/bench_pillarsparse.py benchmarks/data/extra/HB_bcsstk16.mtx \
    --features 256 --block-rows "$r" --spmm-config 16 128 4
done
```

AMD 离线编译也显示精度会影响指令选择。在相同的 SpMM tile 下，gfx942 的 FP32 版本使用 `v_mfma_f32_16x16x4_f32`，gfx1100 的 FP16 输入、FP32 累加版本使用 `v_wmma_f32_16x16x16_f16`，而 gfx1100 的 IEEE FP32 版本使用向量 `v_fmac_f32_e32`。两种行高均得到对应指令。这些架构的吞吐仍待实机测量。[AMD Matrix Core 指令与数据类型](https://rocm.blogs.amd.com/software-tools-optimization/matrix-cores-cdna/README.html)

### 带权 SDDMM 的输出 tile

SDDMM 的 `block_cols` 是输出的 pillar 数，`block_dim` 是每次归约的特征数。16 行 PCSR 取 `block_dim=64` 时，一步计算 `[16,64] @ [64,block_cols] → [16,block_cols]`。左侧取行块的 X 特征，右侧取 pillar 列号对应的 Y 特征并转置。完整 tile 的点积累加后，位图选出要写回的位置，乘对应权值并按 PCSR values 顺序输出。

在 SM89 的 FP32、`tf32x3` 路径上，`16×16` 和 `16×32` 输出 tile 的反汇编均含 `HMMA.1688.F32.TF32`。Triton 3.4 的中间表示显示，4 个 warp 在两种 tile 上的 MMA 布局分别为 `[4,1]` 和 `[1,4]`。后一种布局能让 4 个 warp 各处理 8 个输出列，同一批 X 行可参与 32 个 pillar 的点积。离线编译的 gfx942 FP32 版本对两种 tile 均选用 `v_mfma_f32_16x16x4_f32`，gfx1100 的 FP16 输入、FP32 累加版本均选用 `v_wmma_f32_16x16x16_f16`。AMD 结果仅验证指令选择。

在 SM89 上固定 16 行 PCSR、FP32、`block_dim=64`、4 个 warp，依次测量 32、16、16、32 个输出列。每项先用输入权值校验结果，再取五轮均值的中位数。同一配置在两次测量间复用相同的 PCSR 和稠密输入。下表取两次中位数的平均值，单位 ms。

| 矩阵 | 宽度 64，16×16 | 宽度 64，16×32 | 宽度 256，16×16 | 宽度 256，16×32 |
|---|---:|---:|---:|---:|
| Oregon-1 | 0.294 | 0.164 | 0.948 | 0.486 |
| SNAP/p2p-Gnutella31 | 0.951 | 0.548 | 2.796 | 1.623 |
| HB/bcsstk16 | 0.199 | 0.099 | 0.593 | 0.233 |
| HB/bcsstk17 | 0.331 | 0.151 | 1.101 | 0.469 |

在宽度 256 上进一步调整 `16×16` 的 warp 数，HB/bcsstk16 用 1、2 个 warp 分别为 0.271、0.360 ms，同次 `16×32`、4 个 warp 为 0.237 ms。Oregon-1 对应为 0.925、0.949 和 0.486 ms。基于这批 SM89 FP32 测量，带权 SDDMM 使用现有默认 `(block_cols, block_dim, num_warps) = (32,64,4)`，PCSR 行高可按工作负载单独选择。

```bash
for m in benchmarks/data/Oregon-1.mtx benchmarks/data/extra/{HB_bcsstk16,SNAP_p2p-Gnutella31,HB_bcsstk17}.mtx; do
  for k in 256 64; do
    python benchmarks/bench_pillarsparse.py "$m" --features "$k" --block-rows 16 \
      --sddmm-config 32 64 4 --sddmm-config 16 64 4 \
      --sddmm-config 16 64 4 --sddmm-config 32 64 4
  done
done
```

## 开发顺序

1. 在 SM90 上用同一份 8 行 PCSR 对照原生与 Triton 算子，匹配输入、输出精度和加权语义。在 AMD 上运行同一数值回归，分别记录可执行的架构、误差、转换时间和稳态耗时。
2. Triton 专用的 SpMM 优先用 `block_rows=16` 调优稠密行读取，每组保留 8 行对照。对图和有限元矩阵分别记录列复用、特征宽度和带权 SDDMM 时间。共用一个 PCSR 的应用按两种算子的实际调用次数选择行高。
3. 补充 Triton FP64 和训练接口。为反向传播建立转置结构与 value 位置的对应关系，并在非对称矩形矩阵上验证梯度。
