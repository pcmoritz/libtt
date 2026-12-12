"""int64 tensors hold all 64 bits on TT through torch_tpu, eager and compiled.

Qwen4's N-gram hash multiplies token ids by 63-bit multipliers (module buffers on the device), XORs the products
and takes the remainder by table sizes near 1e7. Every id used to be wrong: int64 tensors were stored in 32 bits.
test_qwen4_hash_contexts runs the hash as SGLang's Qwen4 model does (qwen4_exp.py's _hash_contexts with
_shift_right_ignore_eos), on prefill- and decode-sized contexts.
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


QWEN4_NGRAM = 4
QWEN4_HEADS_PER_NGRAM = 4
QWEN4_EOS = 248044
QWEN4_VOCAB = 248320


def shift_right_ignore_eos(tokens, n):
    """tokens shifted right by n within each EOS-delimited segment, EOS where the shift leaves the segment."""
    batch, length = tokens.shape
    idx = torch.arange(length, device=tokens.device, dtype=torch.long)
    eos_pos = torch.where(tokens == QWEN4_EOS, idx, -1)
    prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([eos_pos.new_full((batch, 1), -1), prev_eos_inclusive[:, :-1]], dim=1)
    pos_in_segment = idx.unsqueeze(0) - (prev_eos + 1)
    src = idx - n
    shifted = tokens.gather(1, torch.clamp(src, min=0).unsqueeze(0).expand(batch, -1))
    valid = (pos_in_segment >= n) & (src.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, tokens.new_full((), QWEN4_EOS))


def qwen4_hash_contexts(contexts, mult, sizes, offsets):
    """The N-gram table ids of each context's last token, for N-grams of 2 to QWEN4_NGRAM tokens."""
    shifted = [contexts] + [shift_right_ignore_eos(contexts, n) for n in range(1, QWEN4_NGRAM)]
    blocks = []
    for i, ngram in enumerate(range(2, QWEN4_NGRAM + 1)):
        mix = shifted[0] * mult[0]
        for pos in range(1, ngram):
            mix = torch.bitwise_xor(mix, shifted[pos] * mult[pos])
        heads = slice(i * QWEN4_HEADS_PER_NGRAM, (i + 1) * QWEN4_HEADS_PER_NGRAM)
        ids = torch.remainder(mix[:, -1:], sizes[heads].view(1, -1)) + offsets[heads].view(1, -1)
        blocks.append(ids)
    return torch.cat(blocks, dim=-1)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("shape", [(4, 64), (8, 4), (1, 1)], ids=["prefill", "decode", "one"])
def test_qwen4_hash_contexts(compiled, shape):
    gen = torch.Generator().manual_seed(0)
    # Odd multipliers below (2**63 - 1) / vocab, as Qwen4's _layer_multiplier_values makes them.
    m_max = ((1 << 63) - 1) // QWEN4_VOCAB
    mult = torch.randint(0, m_max // 2, (QWEN4_NGRAM,), dtype=torch.long, generator=gen) * 2 + 1
    sizes = torch.tensor([10000019 + 40 * i for i in range((QWEN4_NGRAM - 1) * QWEN4_HEADS_PER_NGRAM)])
    offsets = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), sizes[:-1]]), 0)
    contexts = torch.randint(0, QWEN4_VOCAB, shape, dtype=torch.long, generator=gen)
    contexts[0, shape[1] // 2] = QWEN4_EOS
    want = qwen4_hash_contexts(contexts, mult, sizes, offsets)
    fn = torch.compile(qwen4_hash_contexts, backend="tpu", dynamic=False) if compiled else qwen4_hash_contexts
    got = fn(*(t.to("tpu") for t in (contexts, mult, sizes, offsets))).cpu()
    assert got.dtype == torch.int64
    assert torch.equal(got, want)
