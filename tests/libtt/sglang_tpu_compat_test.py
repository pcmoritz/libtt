"""Check the SGLang-TorchTPU hooks without importing TorchTPU or opening devices."""

import inspect
from types import SimpleNamespace

import pytest
from jax_plugins.libtt import sglang_tpu_kernels as kernels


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


def test_skip_twoshot_allreduce_registration():
    collectives = SimpleNamespace(_register_twoshot_from_parallel_state=pytest.fail)
    kernels.PATCHES["sglang_tpu.twolevel_allreduce"](collectives)
    assert collectives._register_twoshot_from_parallel_state() is None
