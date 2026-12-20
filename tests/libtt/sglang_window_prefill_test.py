"""Check sliding-window prefill against absolute cache slots and a dense CPU reference."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax_plugins.libtt import sglang_tpu_kernels


@pytest.mark.parametrize(
    "q_lens,kv_lens,tokens,window,columns,q_scale,read_pages",
    [
        # A short prompt with a window wider than its page table.
        ([60], [101], 64, 256, 4, None, 4),
        # Distinct prefixes, an inactive sequence, and padding after the live tokens.
        ([39, 58, 0], [983, 69, 0], 128, 128, 16, None, 5),
        # The oldest visible key falls on the last row of a page.
        ([64], [382], 64, 128, 8, None, 4),
        # Glimmer 1.5 TP4. A partial final page with a long prefix.
        ([256, 0], [8191, 0], 256, 2048, 161, None, 37),
        # Query scaling takes the gather path even for a small batch.
        ([5, 0], [8191, 0], 8, 2048, 161, 1.0, 34),
    ],
)
def test_sliding_prefill(q_lens, kv_lens, tokens, window, columns, q_scale, read_pages):
    heads, dim, page = 8, 128, 64
    seqs = len(q_lens)
    rng = np.random.default_rng(15)
    scale = dim**-0.5
    dtype = jnp.bfloat16

    def random(shape):
        return rng.standard_normal(shape, dtype=np.float32).astype(dtype)

    # Non-contiguous physical page IDs. Keep page 0 for padding.
    table = np.zeros((seqs, columns), dtype=np.int32)
    counts = [(n + page - 1) // page for n in kv_lens]
    ids = rng.permutation(np.arange(1, sum(counts) + 1, dtype=np.int32))
    for row, count in zip(table, counts):
        row[:count], ids = ids[:count], ids[count:]
    cache = random((max(columns, sum(counts)) + 1, 1, page, 2 * dim))
    q, k, v = random((tokens, heads, dim)), random((tokens, 1, dim)), random((tokens, 1, dim))
    cu = np.cumsum([0, *q_lens], dtype=np.int32)
    lens = np.asarray(kv_lens, dtype=np.int32)
    active = np.count_nonzero(q_lens)
    attention = sglang_tpu_kernels._ragged_paged_attention(types.SimpleNamespace(DEFAULT_MASK_VALUE=-1e30))

    def run(cache, q, k, v, lens, indices, cu):
        return attention(
            q, k, v, cache, lens, indices, cu, cu, jnp.array([0, active, active], jnp.int32),
            None, sm_scale=scale, sliding_window=window, q_scale=q_scale,
        )

    expected = cache.copy()
    for s, length in enumerate(kv_lens):
        rows = np.arange(length - q_lens[s], length)
        sl = slice(cu[s], cu[s + 1])
        expected[table[s, rows // page], 0, rows % page] = np.concatenate((k[sl, 0], v[sl, 0]), axis=-1)
    device = jax.devices("tt")[0]
    args = [jax.device_put(x, device) for x in (cache, q, k, v, lens, table.ravel(), cu)]
    lowered = jax.jit(run, donate_argnums=0).lower(*args)
    # The numerical result alone cannot tell whether the gather was trimmed.
    ir = lowered.as_text()
    assert f"tensor<{seqs}x{read_pages}x1x{page}x{2 * dim}xbf16>" in ir
    update = next(line for line in ir.splitlines() if "@tt.paged_update_cache" in line)
    users = min(tokens, sglang_tpu_kernels.MAX_UPDATE_USERS)
    assert f"tensor<{users}x{columns}xi32>" in update
    out, actual = lowered.compile()(*args)
    np.testing.assert_array_equal(np.asarray(actual), expected)
    out = np.asarray(out).astype(np.float32)
    for s, length in enumerate(kv_lens):
        for t in range(cu[s], cu[s + 1]):
            end = length + t - cu[s + 1] + 1
            rows = np.arange(max(0, end - window), end)
            kv = expected[table[s, rows // page], 0, rows % page].astype(np.float32)
            scores = (q[t].astype(np.float32) @ kv[:, :dim].T) * scale
            weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            reference = (weights / weights.sum(axis=-1, keepdims=True)) @ kv[:, dim:]
            np.testing.assert_allclose(out[t], reference, atol=3e-2, rtol=3e-2)
