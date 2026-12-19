"""torch_tpu's launcher must discover the chips without opening the device."""

import pytest
import torch
import torch_tpu  # noqa: F401
from jax_plugins.libtt import tpu_compat


def test_device_properties_before_init(monkeypatch):
    monkeypatch.delenv("TPU_VISIBLE_DEVICES", raising=False)
    assert not torch.tpu.is_initialized()
    assert torch.accelerator.is_available()
    count = torch.accelerator.device_count()
    props = torch.tpu.get_device_properties()
    assert props.name == "Tenstorrent Blackhole"
    assert props.devices_per_chip == 1
    assert props.hbm_bytes_per_device == props.hbm_bytes_per_chip == 32 * 1024**3
    assert props.sparse_cores_per_device == 0
    assert props.topology() == (count, 1, 1)
    assert props.topology(1) == (1, 1, 1)
    assert not torch.tpu.is_initialized()


def test_visibility_does_not_change_host_topology(monkeypatch):
    monkeypatch.setattr(tpu_compat, "_tenstorrent_device_count", lambda: 4)
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "0,2")
    assert torch.accelerator.device_count() == 2
    assert torch.tpu.get_device_properties().topology() == (4, 1, 1)
    monkeypatch.delenv("TPU_VISIBLE_DEVICES")
    assert torch.accelerator.device_count() == 4


def test_no_chips(monkeypatch):
    monkeypatch.setattr(tpu_compat, "_tenstorrent_device_count", lambda: 0)
    assert not torch.accelerator.is_available()
    with pytest.raises(RuntimeError, match="cannot determine TPU device properties"):
        torch.tpu.get_device_properties()
