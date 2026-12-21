"""The allocator remembers peaks even when no one samples the live buffers."""

import pytest
import torch


def test_peak_memory_between_queries():
    memory = torch.accelerator.memory
    x = torch.randn(1024, 1024, device="tpu")
    torch.accelerator.synchronize()
    memory.reset_peak_memory_stats()
    before = memory.memory_allocated()

    # The temporary must be gone by the next call to memory_stats().
    y = x + 1
    torch.accelerator.synchronize()
    del y

    stats = memory.memory_stats()
    peak = stats["allocated_bytes.all.peak"]
    current = stats["allocated_bytes.all.current"]
    assert peak >= before + x.nbytes
    assert peak > current >= x.nbytes
    assert stats["active_bytes.all.peak"] == peak
    assert stats["reserved_bytes.all.peak"] == 0

    memory.reset_peak_memory_stats()
    assert memory.max_memory_allocated() == current


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32, torch.uint32])
def test_read_complete_tiles_without_device_staging(dtype):
    # Several batches and both tile axes, including arbitrary NaN payloads.
    bits = torch.randint(256, (2, 64, 96 * dtype.itemsize), dtype=torch.uint8)
    memory = torch.accelerator.memory
    torch.accelerator.synchronize()
    before = memory.memory_allocated()
    x = bits.view(dtype).to("tpu")
    torch.accelerator.synchronize()
    resident = memory.memory_allocated()
    assert resident >= before + x.nbytes

    memory.reset_peak_memory_stats()
    result = x.cpu()
    assert torch.equal(result.view(torch.uint8), bits)
    assert memory.max_memory_allocated() == resident


@pytest.mark.parametrize("tail", [0, 128])
def test_flat_bf16_sum_uses_fp32_partials(tail):
    # The columns of the [N / 32, 32] buffer cancel except for one unit.
    # Rounding the column sums to BF16 would lose it.
    x = torch.zeros((1 << 22) + tail, dtype=torch.bfloat16)
    x[::32] = 1
    x[1::32] = -1
    x[-32] = 2
    x = x.to("tpu")
    assert x.sum().item() == 1

    memory = torch.accelerator.memory
    memory.reset_peak_memory_stats()
    before = memory.memory_allocated()
    assert x.sum().item() == 1
    assert memory.max_memory_allocated() - before < x.nbytes // 8
