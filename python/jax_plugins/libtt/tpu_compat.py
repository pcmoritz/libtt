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


class _BlackholeSpec:
    """The fields torch_tpu 0.3 reads to build torch.tpu.get_device_properties()."""

    name = "Tenstorrent Blackhole"
    devices_per_chip = 1
    hbm_bytes_per_chip = hbm_bytes_per_device = 32 * 1024**3  # GDDR6
    sparse_core_spec = None
    version = None  # No corresponding TPU generation.
    bf16_flops_per_chip = bf16_flops_per_device = 0  # Unknown.

    @staticmethod
    def topology(world_size: int | None = None) -> tuple[int, int, int]:
        count = world_size if world_size is not None else _tenstorrent_device_count()
        return count, 1, 1


_BLACKHOLE = _BlackholeSpec()


def _tenstorrent_device_count() -> int:
    try:
        return sum(path.name.isdigit() for path in pathlib.Path("/dev/tenstorrent").iterdir())
    except OSError:
        return 0


def _visible_device_count() -> int:
    count = _tenstorrent_device_count()
    # Like torch_tpu, cap the count only for a valid list of device indices.
    indices = os.environ.get("TPU_VISIBLE_DEVICES", "").split(",")
    if all(index.strip().isdecimal() for index in indices):
        return min(count, len(indices))
    return count


def _tenstorrent_topology(world_size: int | None = None) -> str | None:
    topology = _BLACKHOLE.topology(world_size)
    return ",".join(map(str, topology)) if topology[0] else None


def _patch_hardware(module):
    if hasattr(module, "_hardware_backend"):
        # In 0.3 the Python APIs, including get_device_properties(), all
        # delegate to these PCI probes. Keep the API wrappers and let callers
        # that supply their own PCI or VFIO directories scan them as usual.
        backend = module._hardware_backend

        def patch_probe(name, probe, *, positional=0):
            original = getattr(backend, name)

            def scan(*args, **kwargs):
                if len(args) > positional or "pci_devices_dir" in kwargs or "vfio_dir" in kwargs:
                    return original(*args, **kwargs)
                return probe(*args, **kwargs)

            setattr(backend, name, scan)

        patch_probe("get_tpu_device_count", _tenstorrent_device_count)
        patch_probe("get_visible_tpu_device_count", _visible_device_count)
        patch_probe("get_tpu_topology", _tenstorrent_topology, positional=1)
        patch_probe("get_tpu_spec", lambda: _BLACKHOLE if _tenstorrent_device_count() else None)
    else:  # torch_tpu 0.2.0
        module.get_tpu_device_count = _tenstorrent_device_count
        module.get_tpu_topology = _tenstorrent_topology
        module.get_tpu_device_name = lambda: _BLACKHOLE.name
        module.get_hbm_bytes_per_device = lambda: _BLACKHOLE.hbm_bytes_per_device

    # torch_tpu imports torch before its hardware module.
    import torch

    torch.backends.cuda.enable_flash_sdp(False)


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
            **sglang_tpu_kernels.PATCHES,
            **torchtitan_tpu_kernels.PATCHES,
        }
    ),
)
