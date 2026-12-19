"""Check the SGLang-TorchTPU hooks without importing TorchTPU or opening devices."""

import inspect
import os
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from jax_plugins.libtt import sglang_tpu_kernels as kernels


def test_device_properties_topology():
    # Loading tpu_compat installs import hooks and sets the PJRT path. Keep
    # those changes local to this test in the JAX test process.
    with patch.dict(os.environ), patch.object(sys, "meta_path", sys.meta_path.copy()):
        compat = runpy.run_module("jax_plugins.libtt.tpu_compat")
        patch_device = sys.meta_path[0]._patches["torch_tpu._internal.device._device_module"]

    class Properties:
        pass

    patch_device(SimpleNamespace(_TpuDeviceProperties=Properties))
    assert Properties().topology(4) == (4, 1, 1)
    assert compat["_tenstorrent_topology"](4) == "4,1,1"

    class NativeProperties:
        def topology(self, world_size):
            return (2, 2, 1)

    patch_device(SimpleNamespace(_TpuDeviceProperties=NativeProperties))
    assert NativeProperties().topology(4) == (2, 2, 1)


def test_ragged_attention_optional_arguments():
    module = SimpleNamespace(DEFAULT_MASK_VALUE=-1e30)
    kernels.PATCHES["sglang_tpu.attention.pallas.ragged_paged_attention_v3"](module)
    attention = module.ragged_paged_attention
    # Older callers pass 11 positional arguments. Newer callers also pass
    # rel_r, rel_proj and token_sink, all None for Glimmer.
    for arity in (11, 14):
        inspect.signature(attention).bind(*([None] * arity))
    for position in (11, 12, 13):
        args = [None] * 14
        args[position] = object()
        with pytest.raises(NotImplementedError):
            attention(*args)


def test_tpu_specific_export_and_collective_hooks():
    export = SimpleNamespace()
    kernels.PATCHES["sglang_tpu.pallas_export"](export)
    with export.tpu_info_for_cpu_export() as info:
        assert info is None

    collectives = SimpleNamespace()
    kernels.PATCHES["sglang_tpu.twolevel_allreduce"](collectives)
    assert collectives._register_twoshot_from_parallel_state() is None
