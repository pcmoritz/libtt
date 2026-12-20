"""Runs torch_tpu on libtt in every Python process of torch_tpu's tests.

The test runner puts this directory on PYTHONPATH, so that the processes the
tests start load libtt as torch_tpu's "tpu" PJRT plugin too.
"""

import os

from jax_plugins.libtt import tpu_compat

# Exercise the no-device path before torch_tpu first probes the host.
if os.environ.get("LIBTT_TEST_NO_TPU") == "1":
    tpu_compat._tenstorrent_device_count = lambda: 0
