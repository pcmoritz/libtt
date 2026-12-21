# libtt

`libtt.so` is a Bazel-built PJRT plugin for Tenstorrent devices. The PJRT
implementation comes from the pinned `tt-xla` repository, with `tt-mlir` and
`tt-metal` built through Bazel overlays in this repository. Everything needed
to run Jax code (including the tt-metal runtime and compiler) is bundled into
the `libtt.so` file. We also apply patches so sglang-jax works out of the box.

The local code in this repository is intentionally small:

- it materializes the embedded TT-Metal runtime archive before the plugin starts;
- it links the upstream `tt-xla` PJRT plugin into the final shared library;
- it hides internal symbols so the shared object only exports the PJRT entrypoints.

## Build

```bash
bazel build //:jax_tt_plugin_wheel
python -m pip install bazel-bin/jax_tt_plugin-0.2.2-py3-none-linux_x86_64.whl
```

The wheel contains `libtt.so` and libtt's JAX initialization hook.

## Local tensor parallelism

See [Qwen3-8B on two QuietBox chips](docs/qwen3-8b-quietbox-tp2.md) for the
single-process TP2 launch recipe and multi-chip regression tests.
PyTorch runs one process per chip instead: see
[multi-process tensor parallelism](docs/torch-tpu.md#multi-process-tensor-parallelism)
for torchrun and SGLang-TorchTPU's `--tp-size`.

## PyTorch

See [PyTorch with torch_tpu](docs/torch-tpu.md): with `LIBTT_TPU_COMPAT=1`,
torch_tpu runs on Tenstorrent devices through `libtt.so`.
[SGLang-TorchTPU](docs/sglang-torchtpu.md) serves models through it.

## JAX tests

Run the upstream JAX smoke tests against this checkout's plugin wheel:

```bash
bazel test //tests:jax_smoke_tests --test_output=streamed
```

Pass pytest arguments to the broader runner with `--test_arg`. For example,
collect a test file without the runner eagerly opening the TT device:

```bash
bazel test //tests:jax_test_suite \
  --test_arg=--skip-device-check \
  --test_arg=--collect-only \
  --test_arg=tests/lax_numpy_test.py
```

Run the full supported JAX test suite with:

```bash
bazel test //tests:jax_test_suite \
  --test_output=streamed \
  --nocache_test_results \
  --test_timeout=43200 \
  --test_arg=tests \
  --test_arg=--ignore=tests/x64_context_test.py \
  --test_arg=--ignore=tests/lax_metal_test.py \
  --test_arg=--ignore=tests/ann_test.py \
  --test_arg=--ignore=tests/colocated_python_test.py \
  --test_arg=--ignore=tests/compilation_cache_test.py \
  --test_arg=--ignore=tests/pallas \
  --test_arg=--ignore=tests/profiler_test.py \
  --test_arg=--ignore=tests/mosaic \
  --test_arg=--ignore=tests/multiprocess \
  --test_arg=--ignore=tests/documentation_coverage_test.py \
  --test_arg=--ignore=tests/sparse_bcoo_bcsr_test.py \
  --test_arg=--ignore=tests/sparse_test.py \
  --test_arg=--ignore=tests/sparsify_test.py \
  --test_arg=--deselect=tests/blocked_sampler_test.py::BlockedFoldInTest::test_blocked_fold_in_shape_invariance_4096x512_vs_1024x2048 \
  --test_arg=--deselect=tests/logging_test.py::LoggingTest::test_no_log_spam \
  --test_arg=--deselect=tests/logging_test.py::LoggingTest::test_subprocess_cpp_logging_level \
  --test_arg=--deselect=tests/logging_test.py::LoggingTest::test_subprocess_double_logging_absent \
  --test_arg=--deselect=tests/logging_test.py::LoggingTest::test_subprocess_stderr_debug_logging \
  --test_arg=--deselect=tests/logging_test.py::LoggingTest::test_subprocess_stderr_info_logging \
  --test_arg=--deselect=tests/logging_test.py::LoggingTest::test_subprocess_toggling_logging_level \
  --test_arg=--override-ini=addopts= \
  --test_arg=-p \
  --test_arg=no:faulthandler \
  --test_arg=-p \
  --test_arg=no:benchmark \
  --test_arg=--tb=no \
  --test_arg=-v
```

On one Blackhole P150a with JAX 0.11.2, `f7d91bae` (December 2026) had
**26,257 passed, 1,516 failed and 6,738 skipped**.

## torch_tpu tests

Run a few of [torch_tpu](docs/torch-tpu.md)'s tests against this checkout's
plugin wheel:

```bash
bazel test //tests:torch_tpu_smoke_tests --test_output=streamed
```

Run all of torch_tpu's tests, from its 0.3.0 release branch with the matching
wheel from PyPI:

```bash
bazel test //tests:torch_tpu_test_suite \
  --test_output=streamed \
  --nocache_test_results \
  --test_timeout=7200
```

Each test file runs in its own pytest process, with its log and JUnit XML in
`bazel-testlogs/tests/torch_tpu_test_suite/test.outputs/`. The op tests compare
with CPU instead of GPU golden files, on three samples per op and dtype. Five
files are left out because they need torchcomms, TSL protos or TorchTitan's
internal SimpleFSDP test setup. Select test files or directories with
`--test_arg`. Other arguments go to pytest.

```bash
bazel test //tests:torch_tpu_test_suite --test_arg=tests/compile --test_arg=-x
```

Bazel gives tests a fresh home directory, so tt-metal rebuilds its kernel cache
in every run. Add `--test_env=TT_METAL_CACHE=$HOME/.cache` to reuse
`~/.cache/tt-metal-cache` instead.

December 2026 results on one Blackhole P150a with torch_tpu 0.3.0 and
PyTorch 2.14.0. Both runs used `f7d91bae`'s test runner and `tpu_compat.py`
so torch_tpu could discover the device with the `v0.2.2` plugin.

| libtt | Files passed | Passed | Failed | Errors | Skipped | Subtests passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.2.2` | 145/238 | 10,507 | 2,069 | 34 | 383 | 15,368 |
| `f7d91bae` | 152/238 | 10,626 | 1,863 | 34 | 383 | 15,461 |

We ran 30 files with multi-device tests separately, allowing 60 seconds per
test and six minutes per file. Both runs timed out on the same 22 files,
and `test_pinned_host_oom` aborted `errors_test.py` before it reported results.
Of 11,939 matched tests, 148 went from failing to passing and 12 regressed.
Eleven regressions check peak memory, which `v0.2.2` left unset. The other
is `test_embedding_bag_empty_bag`.

A targeted rerun at `a642cf58` passed 9 of those 12 tests, including
`test_embedding_bag_empty_bag`. The remaining peak memory failures were
both modes of `test_peak_memory_of_view_writes` and the `mm_out_rhs`
subtest of `test_binary_inplace_donates_second_input_peak_memory_in_defer_never`.

## libtt tests

Run libtt's regression tests against this checkout's plugin wheel:

```bash
bazel test //tests:libtt_test_suite --test_output=streamed
```

Tests live in `tests/libtt/`. New `*_test.py` files are discovered automatically.
Pass pytest arguments with `--test_arg`, for example to run only integer-sum tests:

```bash
bazel test //tests:libtt_test_suite --test_arg=-k --test_arg=int32_sum
```

## Compile a program offline

The compile option `export_path=DIR` makes the plugin write each program's IR at
every stage to `DIR/irs/` (with torch_tpu, set
`TORCH_TPU_INTERNAL_XLA_OPTIONS="export_path=DIR"`). Among them,
`DIR/irs/ttir_to_ttnn_<id>.mlir` is the input of the TTIR-to-TTNN pipeline, and
its first line is a comment holding that pipeline with the options the plugin
set (those that differ from tt-mlir's defaults). Build `ttmlir-opt` from this
checkout's patched tt-mlir and rerun the compile:

```bash
bazel build -c opt @tt_mlir_src//:ttmlir_opt
F=DIR/irs/ttir_to_ttnn_<id>.mlir
bazel-bin/external/+git_repository+tt_mlir_src/ttmlir_opt $F "$(sed -n '1s#^// ##p' $F)" -o ttnn.mlir
```

With `--mlir-print-debuginfo`, the output is the plugin's own `ttnn_<id>.mlir`,
but for a final newline and the numbers in trace function names (`trace_<n>_`),
which count the traced programs the process compiled before. Processes sharing
one `export_path` (the ranks of a TP server) name files by the millisecond, so a
few files written at the same moment overwrite each other. At
`optimization_level` 1 and above, the optimizer
asks TTNN's op model about each candidate layout. The plugin answers those
queries on the live device; offline, tt-mlir opens a mock device that it models
on the machine's chips when they are present (it reads their descriptions).

## Qwen3 With SGLang-JAX

Build the plugin wheel first:

```bash
cd /path/to/libtt
bazel build //:jax_tt_plugin_wheel
export LIBTT_WHEEL="$PWD/bazel-bin/jax_tt_plugin-0.2.2-py3-none-linux_x86_64.whl"
```

Then check out SGLang-JAX, which includes the TT backend:

```bash
export SGLANG_JAX_DIR="$HOME/sglang-jax"
git clone https://github.com/sgl-project/sglang-jax.git "$SGLANG_JAX_DIR"
```

Create a Python environment for that checkout, install SGLang-JAX and the
plugin wheel, then start a Qwen3-8B server with the TT backend:

```bash
cd "$SGLANG_JAX_DIR"
uv venv --python 3.12
uv pip install --python .venv/bin/python \
  -e python \
  jax==0.11.1 \
  jaxlib==0.11.1 \
  "$LIBTT_WHEEL"

env -u TT_METAL_RUNTIME_ROOT \
  PYTHONPATH="$SGLANG_JAX_DIR/python" \
  JAX_PLATFORMS=tt \
  JAX_USE_SHARDY_PARTITIONER=true \
  JAX_COMPILATION_CACHE_DIR=/tmp/sglang-jax-qwen3-8b-jax-cache \
  .venv/bin/python -m sgl_jax.launch_server \
    --model-path Qwen/Qwen3-8B \
    --host 127.0.0.1 \
    --port 31000 \
    --device tt \
    --dtype bfloat16 \
    --attention-backend tt \
    --max-running-requests 2 \
    --max-total-tokens 1024 \
    --max-prefill-tokens 256 \
    --chunked-prefill-size 256 \
    --page-size 32 \
    --watchdog-timeout 1200 \
    --disable-precompile \
    --skip-server-warmup \
    --disable-overlap-schedule \
    --disable-radix-cache
```

The TT backend records and replays the fixed-shape prefill and decode graphs.
This avoids dispatching the model's prefill operations individually from the
host.

Because the example disables precompilation and server warmup, the first two
requests can spend substantial time compiling programs and capturing traces.
Warm each input bucket before measuring it. With the five-token prompt below,
SGLang-JAX pads prefill to one 32-token tile.

In another terminal, generate 128 tokens:

```bash
curl -sS http://127.0.0.1:31000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":128}}'
```

On a P150, generation should be about 30 tokens per second after the compile
and trace-capture warmups. Actual throughput also depends on the host CPU's
power profile and core placement.

### Host CPU power profile

On Linux with `power-profiles-daemon` and a supported `performance` profile,
prepend `powerprofilesctl launch --profile performance` to the server command
above (before `env`). The profile hold ends when the server exits.

This affects the whole system and can increase heat and power use; it does
not lock CPU frequency or prevent thermal throttling.

### Run MMLU

Leave the server running and use the evaluator included in the PR checkout.
Start with ten examples to verify the setup:

```bash
cd "$SGLANG_JAX_DIR"
PYTHONPATH="$SGLANG_JAX_DIR/python" \
  .venv/bin/python test/srt/run_eval.py \
    --host 127.0.0.1 \
    --port 31000 \
    --model Qwen/Qwen3-8B \
    --eval-name mmlu \
    --num-examples 10 \
    --num-threads 2 \
    --max-tokens 1024
```

The evaluator downloads the MMLU data on first use. It samples examples with a
fixed seed and writes the score, per-category metrics, and reports to
`/tmp/mmlu_Qwen_Qwen3-8B.{json,html}`. Use `--num-examples 200` for the
CI-sized accuracy check, or remove `--num-examples` to evaluate the complete
dataset. Keep `--num-threads` no larger than the server's
`--max-running-requests` value.

The first run may compile and capture additional prompt-length buckets. Reuse
the same server and compilation cache for subsequent accuracy or performance
runs.
