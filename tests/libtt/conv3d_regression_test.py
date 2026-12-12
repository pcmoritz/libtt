"""Conv3D input dilation and grouped weights stay on the device."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax


@pytest.mark.parametrize("level", ["O0", "O1"])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, np.float16, np.float32])
@pytest.mark.parametrize(
    "shape,outputs,groups,dilation,padding",
    [
        ((1, 2, 4, 5, 4), 3, 1, (1, 1, 1), 1),
        ((1, 2, 4, 5, 4), 3, 1, (2, 1, 2), 1),
        ((1, 4, 4, 5, 4), 6, 2, (1, 1, 1), 1),
        ((1, 3, 4, 5, 4), 3, 3, (1, 1, 1), 1),
        # Four output channels occupy rows padded to 32 on the device.
        ((2, 1, 7, 7, 6), 4, 1, (1, 1, 1), 3),
    ],
    ids=["plain", "input-dilation", "grouped", "depthwise", "padded-rows"],
)
def test_conv3d_weights(level, dtype, shape, outputs, groups, dilation, padding, tmp_path):
    # Small integers keep the reference exact through bfloat16 convolution.
    rng = np.random.default_rng(42)
    x = rng.integers(-2, 3, shape).astype(dtype)
    w = rng.integers(-2, 3, (outputs, shape[1] // groups, 2, 2, 2)).astype(dtype)

    def conv(x, w):
        return lax.conv_general_dilated(
            x, w, (1, 1, 1), ((padding, padding),) * 3,
            lhs_dilation=dilation,
            feature_group_count=groups,
        )

    options = {"optimization_level": level, "export_path": str(tmp_path)}
    run = jax.jit(conv, compiler_options=options)
    actual = run(*jax.device_put((x, w), jax.devices("tt")[0]))
    expected = jax.jit(conv)(*jax.device_put((x, w), jax.devices("cpu")[0]))
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    ir = "\n".join(p.read_text() for p in (tmp_path / "irs").glob("ttnn_[0-9]*.mlir"))
    # Metal's grouped weight helper copies weights to the host internally.
    prepare = [line for line in ir.splitlines() if '"ttnn.prepare_conv3d_weights"' in line]
    assert prepare and all("groups = 1 :" in line for line in prepare), prepare
    assert '"ttnn.from_device"' not in ir
