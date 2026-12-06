"""TPU compatibility mode: runs torch_tpu on Tenstorrent devices.

`LIBTT_TPU_COMPAT=1` imports this module at interpreter startup (through
`libtt_tpu_compat.pth`), before torch_tpu loads:

- torch_tpu loads its "tpu" PJRT plugin from `TPU_LIBRARY_PATH`, which now
  defaults to this package's `libtt.so`.
- torch_tpu only opens a device when its PCI scan finds a Google TPU, so its
  device count, topology, name and memory describe the Tenstorrent chips
  instead. The topology is a line of chips; `python -m torch.tpu.distributed`
  uses it to set up the launch environment for `torchrun`.
- libtt reports the platform as "tpu", so torch_tpu compiles its eager ops as it
  does on a TPU, which libtt doesn't trace.
- torch_tpu's flash attention is a Pallas kernel that only TPUs run, so
  `scaled_dot_product_attention` takes its StableHLO implementation instead.
- SGLang-TorchTPU's attention and gated DeltaNet kernels run as JAX
  (`sglang_tpu_kernels`, `sglang_tpu_gdn`).
- TorchTitan's TPU trainer's splash attention and fused loss run tt-train's
  fused attention and cross-entropy, Qwen3.5's gated RMSNorm its PyTorch path,
  and Llama 3's rotary embedding rotates pairs without a [..., D/2, 2] view;
  miles' torchtitan trainer's splash attention runs the same attention
  (`torchtitan_tpu_kernels`).
- `x ** 2` and `x ** 3` of a floating-point tensor run as products, as PyTorch
  computes them on a CPU: torch_tpu hands its programs a Python exponent as a
  tensor, so the compiler can't see it is an integer and runs the floating-point
  power kernel, 2 ** (y * log2(x)).
"""

import importlib.abc
import importlib.util
import os
import pathlib
import sys

_HARDWARE_MODULE = "torch_tpu._internal.utils.hardware"
_TORCH_TPU_MODULE = "torch_tpu"
# Each Blackhole chip has 32 GB of GDDR6.
_BLACKHOLE_DRAM_BYTES = 32 * 1024**3


def _tenstorrent_device_count() -> int:
    try:
        return sum(path.name.isdigit() for path in pathlib.Path("/dev/tenstorrent").iterdir())
    except OSError:
        return 0


def _tenstorrent_topology(world_size: int | None = None) -> str | None:
    count = world_size if world_size is not None else _tenstorrent_device_count()
    return f"{count},1,1" if count else None


def _patch_hardware(module):
    module.get_tpu_device_count = _tenstorrent_device_count
    module.get_tpu_topology = _tenstorrent_topology
    module.get_tpu_device_name = lambda: "Tenstorrent Blackhole"
    module.get_hbm_bytes_per_device = lambda: _BLACKHOLE_DRAM_BYTES
    # torch_tpu imports torch before its hardware module.
    import torch

    torch.backends.cuda.enable_flash_sdp(False)


# Keeps the kernel registered: a torch.library.Library drops its kernels when it is collected.
_INTEGER_POW = None


def _patch_integer_pow(_module):
    """`aten::pow.Tensor_Scalar` on torch_tpu tensors, with x ** 2 and x ** 3 of a
    floating-point x as products (x * x and x * x * x, as PyTorch's CPU kernel
    computes them).

    torch_tpu promotes a Python exponent to a tensor, which its programs take as
    an argument (scalars stay out of its compile cache key). libtt then sees
    pow(x, y) with y unknown and lowers it to ttnn.pow on two tensors, the SFPU
    kernel 2 ** (y * log2(x)), instead of the products a constant 2 or 3 gets.
    Every other exponent and dtype goes to torch_tpu's own kernel. torch_tpu
    registers only `pow.Tensor_Scalar_out`, so this functional kernel overrides
    nothing of it.
    """
    global _INTEGER_POW
    import torch

    pow_out = torch.ops.aten.pow.Tensor_Scalar_out

    def pow_tensor_scalar(self, exponent):
        if self.is_floating_point() and type(exponent) in (int, float) and exponent in (2, 3):
            square = torch.mul(self, self)
            return square if exponent == 2 else torch.mul(square, self)
        out = torch.empty(self.shape, dtype=torch.result_type(self, exponent), device=self.device)
        return pow_out(self, exponent, out=out)

    _INTEGER_POW = torch.library.Library("aten", "IMPL")
    _INTEGER_POW.impl("pow.Tensor_Scalar", pow_tensor_scalar, "PrivateUse1")


class _PatchModules(importlib.abc.MetaPathFinder):
    """Runs `patches[name](module)` once module `name` is imported."""

    def __init__(self, patches):
        self._patches = dict(patches)

    def find_spec(self, name, path, target=None):
        patch = self._patches.pop(name, None)
        if patch is None:
            return None
        if not self._patches:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        exec_module = spec.loader.exec_module

        def patched_exec_module(module):
            exec_module(module)
            patch(module)

        spec.loader.exec_module = patched_exec_module
        return spec


os.environ.setdefault("TPU_LIBRARY_PATH", str(pathlib.Path(__file__).with_name("libtt.so")))
# libtt.so reads it too; torch_tpu's tests turn compatibility mode on by import.
os.environ["LIBTT_TPU_COMPAT"] = "1"

from jax_plugins.libtt import sglang_tpu_kernels  # noqa: E402
from jax_plugins.libtt import torchtitan_tpu_kernels  # noqa: E402

sys.meta_path.insert(
    0,
    _PatchModules(
        {
            _HARDWARE_MODULE: _patch_hardware,
            _TORCH_TPU_MODULE: _patch_integer_pow,
            **sglang_tpu_kernels.PATCHES,
            **torchtitan_tpu_kernels.PATCHES,
        }
    ),
)
