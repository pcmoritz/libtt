"""int64 tensors hold all 64 bits on TT through torch_tpu, eager and compiled.

Qwen4's N-gram hash multiplies token ids by 63-bit multipliers (module buffers on the device), XORs the products
and takes the remainder by table sizes near 1e7. Every id used to be wrong: int64 tensors were stored in 32 bits.
"""

import pytest
import torch
import torch_tpu  # noqa: F401

MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
SIZES = [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000081, 20000101]


def ngram_ids(tokens, mult, sizes):
    mix = tokens[:, 0] * mult[0]
    for p in range(1, 3):
        mix = torch.bitwise_xor(mix, tokens[:, p] * mult[p])
    return torch.remainder(mix[:, None], sizes[None, :])


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_ngram_hash(compiled):
    gen = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 248320, (256, 3), dtype=torch.long, generator=gen)
    mult = torch.tensor(MULTIPLIERS, dtype=torch.long)
    sizes = torch.tensor(SIZES, dtype=torch.long)
    want = ngram_ids(tokens, mult, sizes)
    fn = torch.compile(ngram_ids, backend="tpu") if compiled else ngram_ids
    dev = torch.device("tpu")
    got = fn(tokens.to(dev), mult.to(dev), sizes.to(dev)).cpu()
    assert got.dtype == torch.int64
    assert torch.equal(got, want)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_values_beyond_32_bits(compiled):
    a = torch.tensor([1 << 40, -(1 << 50), 3, (1 << 62) + 5], dtype=torch.long)

    def f(a):
        return (a * 3 + (1 << 33)) // 7, a > (1 << 35), (a >> 20) & 0xFFFFFF

    fn = torch.compile(f, backend="tpu") if compiled else f
    got = fn(a.to("tpu"))
    for g, w in zip(got, f(a)):
        assert torch.equal(g.cpu(), w)
