"""Launch policy for PCSR SpMM. Group 0 selects the general kernel."""

import torch


def spmm_config(a, x, out, accum_dtype, group_size, block_cols, block_dim, num_warps):
    if group_size is not None and (
        type(group_size) is not int or group_size not in (0, 1, 2, 4, 8)
    ):
        raise ValueError("group_size must be None, 0, 1, 2, 4 or 8")
    if num_warps is not None and (num_warps < 1 or num_warps & (num_warps - 1)):
        raise ValueError("num_warps must be a positive power of two")
    # An explicit tile/warp override retains the existing tuning API.
    auto = (
        group_size is None
        and block_cols is None
        and num_warps is None
        and x.device.type == "mlu"
        and "MLU590" in torch.mlu.get_device_name(x.device)
    )
    if auto or group_size:
        off, meta, val = a.pcsr_block_offsets, a.pcsr_pillar_metadata, a.pcsr_values
        eligible = (
            a.block_rows == 16
            and x.shape[1] == block_dim == 128
            and off.dtype == torch.int32
            and meta.dtype == torch.uint32
            and x.dtype == val.dtype == torch.bfloat16
            and accum_dtype == out.dtype == torch.float32
            and out.is_contiguous()
            and max(t.numel() * t.element_size() for t in (off, meta, val, x, out))
            < 2**31
        )
        if eligible:
            g = 8 if auto else group_size
            c = block_cols if block_cols is not None else (256 if auto else 32)
            w = num_warps or (1 if x.device.type == "mlu" else 4)
            return g, c, w
        if group_size:
            raise ValueError(
                "grouped SpMM requires PCSR16 (int32/uint32), K=block_dim=128, "
                "BF16 values/features, FP32 accumulation and contiguous FP32 "
                "output, each buffer smaller than 2 GiB"
            )
    return 0, 32 if block_cols is None else block_cols, num_warps or 4


def spmm_batches(device, blocks, group, width_tiles, warps):
    """Return block-aligned slices. Offsets retain global pillar/value indices."""
    step = blocks
    if device.type == "mlu":
        programs = 65532 // (width_tiles * warps)
        if not programs:
            raise ValueError("SpMM output width exceeds MLU launch limit")
        step = programs * max(1, group)
    for start in range(0, blocks, step):
        yield start, min(blocks - start, step)
