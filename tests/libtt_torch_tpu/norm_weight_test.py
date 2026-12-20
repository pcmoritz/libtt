"""Keep the weight offset inside the multiplication in Gemma-style norms."""

import torch
import torch_tpu  # noqa: F401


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
