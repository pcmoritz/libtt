"""The allocator remembers peaks even when no one samples the live buffers."""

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
