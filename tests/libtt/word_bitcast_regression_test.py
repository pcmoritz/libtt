"""Width-changing bitcasts split and pack the last axis in little-endian order."""

import jax
import numpy as np
import pytest
from jax import lax


@pytest.mark.parametrize("level", ["O0", "O1"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(), (17,), (2, 35)])
def test_word_bitcast(level, dtype, shape, tmp_path):
    words = np.resize(np.array([0xFF00807F, 0, 0xFFFFFFFF, 0x12345678], np.uint32), shape)
    lanes = words.reshape(-1).view(dtype).reshape(*shape, -1)
    device = jax.devices("tt")[0]

    # Compile the two directions separately so a round trip cannot be folded.
    for src, expected in [(words, lanes), (lanes, words)]:
        options = {"optimization_level": level, "export_path": str(tmp_path)}
        run = jax.jit(lambda x: lax.bitcast_convert_type(x, expected.dtype), compiler_options=options)
        actual = run(jax.device_put(src, device))
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(np.asarray(actual), expected)

    irs = [p.read_text() for p in (tmp_path / "irs").glob("ttnn_[0-9]*.mlir")]
    assert irs
    assert not any('"ttnn.from_device"' in ir for ir in irs)
