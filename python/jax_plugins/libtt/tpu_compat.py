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
"""

import importlib.abc
import importlib.util
import os
import pathlib
import sys

_HARDWARE_MODULE = "torch_tpu._internal.utils.hardware"
_DEVICE_MODULE = "torch_tpu._internal.device._device_module"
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


def _patch_device_module(module):
    # Newer TorchTPU asks the device properties for the topology of `world_size` chips
    # (SGLang-TorchTPU's single-host TP setup); torch_tpu 0.2.0's properties lack it.
    if not hasattr(module._TpuDeviceProperties, "topology"):
        module._TpuDeviceProperties.topology = lambda self, world_size=None: tuple(
            int(d) for d in _tenstorrent_topology(world_size).split(",")
        )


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
            _DEVICE_MODULE: _patch_device_module,
            **sglang_tpu_kernels.PATCHES,
            **torchtitan_tpu_kernels.PATCHES,
        }
    ),
)
