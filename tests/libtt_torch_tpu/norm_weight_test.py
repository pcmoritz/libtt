"""Keep the weight offset inside the multiplication in Gemma-style norms."""

import os
import subprocess
import sys

import pytest
import torch
import torch_tpu  # noqa: F401


@pytest.fixture(autouse=True)
def _fresh_compile(tmp_path, monkeypatch):
    # A cached program skips IR export and can mask a change in reassociation.
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "cache"))


def _run_residual_norm():
    # SGLang's GemmaRMSNorm.forward_native returns both the normalized value
    # and the BF16 residual consumed by the next layer.
    def norm(x, residual, weight):
        residual = x + residual
        h = residual.float()
        h = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-6)
        return (h * (1.0 + weight.float())).to(x.dtype), residual

    torch.manual_seed(97)
    x = torch.randn(1, 5120, dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    weight = torch.randn(5120, dtype=x.dtype) * 0.125
    expected, expected_sum = norm(x, residual, weight)
    compiled = torch.compile(norm, backend="tpu", fullgraph=True, dynamic=False)
    actual, actual_sum = compiled(x.to("tpu"), residual.to("tpu"), weight.to("tpu"))
    assert torch.equal(actual_sum.cpu(), expected_sum)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-2, rtol=1e-2)


def test_norm_weight_fusion(tmp_path):
    env = os.environ.copy()
    options = env.get("TORCH_TPU_INTERNAL_XLA_OPTIONS", "")
    env["TORCH_TPU_INTERNAL_XLA_OPTIONS"] = f"{options} export_path={tmp_path}".strip()
    subprocess.run([sys.executable, __file__], check=True, timeout=600, env=env)

    # Reassociation still emits a residual norm, but with a zero offset
    # and a second, unweighted RMSNorm for the extra add.
    programs = [p.read_text() for p in (tmp_path / "irs").glob("ttnn_runtime_*.mlir")]
    assert any(
        '"ttnn.rms_norm_residual"' in line and "weight_offset = 1.000000e+00" in line
        for ir in programs
        for line in ir.splitlines()
    ), "the residual RMSNorm did not fold the +1 weight offset"
    assert not any('"ttnn.rms_norm"' in ir for ir in programs), "unexpected standalone RMSNorm"


def test_norm_weight_rounding():
    def scale(x, weight):
        return x * (1.0 + weight)

    # In FP32, 1 + half an ulp rounds to 1. Distributing the multiply
    # instead adds three quarters of an ulp to 1.5 and rounds up.
    x = torch.full((1, 5120), 1.5, dtype=torch.float32)
    weight = torch.full((5120,), 2**-24, dtype=torch.float32)
    expected = scale(x, weight)
    assert not torch.equal(expected, x + x * weight)
    compiled = torch.compile(scale, backend="tpu", fullgraph=True, dynamic=False)
    actual = compiled(x.to("tpu"), weight.to("tpu")).cpu()
    assert torch.equal(actual, expected)


if __name__ == "__main__":
    _run_residual_norm()
