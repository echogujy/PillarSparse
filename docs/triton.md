# PillarSparse 的 Triton 拓展

首批跨架构验证覆盖论文的两个前向算子，SpMM 和带权 SDDMM。它们复用同一份 PCSR 以及同一套位图解码。`spmv`、`softmax` 和 `log_softmax` 也沿用该格式。这个分支的开发、数据兼容性测试和基准都在 PillarSparse 仓库中完成。

## 存储与精度

设存储行高为 `R`。每个行块保存起始 pillar 和 value 的两个游标，最后一行保存总数。每个 pillar 保存列号和一个 32 位编码字，高 `R` 位记录块内哪些行有值，低 `32-R` 位记录 pillar 在本块的 value 起始偏移。当前行之前的置位数给出其值在 pillar 内的序号。Triton 的 tile 可以补齐，解码和写回始终使用矩阵的存储行高。Triton 和 SciPy 转换器会合并重复坐标的权值并检查块内偏移能否表示。

前向计算支持 FP16、BF16、FP32 稠密输入，默认 FP32 累加。SpMM 默认输出 FP32，SDDMM 默认输出第一项稠密输入的 dtype，可指定 `out_dtype=torch.float32`。FP32 点积在 CUDA 路径默认取 `tf32x3`，在 HIP 路径默认取 `ieee`。带权 SDDMM 在写回 PCSR values 前乘以原稀疏权值。

PyTorch 转换的 `backend="auto"` 在 CPU 上使用 SciPy，在带 Triton 的 GPU 安装中使用 Triton。在仅装有原生扩展的 GPU 环境中可以调用原生转换器。显式 `backend="native"` 选择论文实现，`"torch"` 使用 GPU 上的 torch scatter 编码，`"scipy"` 在 CPU 构造结果。原版 raw CUDA API 使用 8 行编码及 int32 行块游标。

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

## 开发顺序

1. 在 SM90 上用同一份 8 行 PCSR 对照原生与 Triton 算子，匹配输入、输出精度和加权语义。在 AMD 上运行同一数值回归，分别记录可执行的架构、误差、转换时间和稳态耗时。
2. 优先优化 SpMM 的稠密行读取。在低列复用的图和高列复用的有限元矩阵上扫描 `block_cols`、`block_dim` 和 `num_warps`，结合每块 pillar 数和特征宽度决定平台配置。
3. 补充 Triton FP64 和训练接口。为反向传播建立转置结构与 value 位置的对应关系，并在非对称矩形矩阵上验证梯度。
