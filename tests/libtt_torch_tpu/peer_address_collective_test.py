"""Collectives between processes whose buffers' addresses differ.

ttnn's collectives write to their peers at the addresses of their own buffers,
which processes driving one chip each need not share: here rank 1 holds an extra
buffer first. The unicast all-gather trades output addresses between neighbors
and the line reduce-scatter intermediate addresses. All-reduces, gathers and
scatters of padded or unaligned dimensions, and the bytes of object collectives
are built from them; decode-sized all-reduces exchange into their program's own
scratch. The 512 MB all-gather result stays where the peers wrote it, and the
reduce-scatter, whose intermediate takes twice its 256 MB input, runs in two
pieces. Point-to-point transfers between four processes leave each process with
neither endpoint of half of them: it still builds the transfer, so that it
allocates the transfer's semaphore in step with the others.
"""

import os
import pathlib
import socket
import subprocess
import sys

import pytest

CODE = """
import os

import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401
from torch.tpu import distributed

ROWS, COLUMNS = 4096, 16384


def worker(rank):
    # torch_tpu binds a process to the chip of its local rank.
    os.environ["RANK"] = os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = os.environ["LOCAL_WORLD_SIZE"] = "2"
    dist.init_process_group("tpu_dist", rank=rank, world_size=2)
    held = None
    if rank == 1:
        # Rank 1's later buffers land at other addresses than rank 0's.
        held = torch.full((3, 1024, 1024), 7.0, device="tpu")
        held.sum().item()
    values = torch.arange(ROWS * COLUMNS, dtype=torch.float32).reshape(ROWS, COLUMNS) % 251
    x = (values + 1000 * rank).to("tpu")

    for _ in range(2):
        gathered = torch.empty(2 * ROWS, COLUMNS, device="tpu")
        dist.all_gather_into_tensor(gathered, x)
        assert torch.equal(gathered.cpu(), torch.cat([values, values + 1000])), "all-gather"

        scattered = torch.empty(ROWS // 2, COLUMNS, device="tpu")
        dist.reduce_scatter_tensor(scattered, x)
        want = (2 * values + 1000)[rank * ROWS // 2 : (rank + 1) * ROWS // 2]
        assert torch.equal(scattered.cpu(), want), "reduce-scatter"

        # An all-reduce as a reduce-scatter and an all-gather.
        summed = x.clone()
        dist.all_reduce(summed)
        assert torch.equal(summed.cpu(), 2 * values + 1000), "all-reduce"

    # Padded and unaligned dimensions, a scalar and a maximum.
    small = torch.arange(3 * 50, dtype=torch.float32).reshape(3, 50) + 100 * rank
    gathered = torch.empty(6, 50, device="tpu")
    dist.all_gather_into_tensor(gathered, small.to("tpu"))
    assert torch.equal(gathered.cpu(), torch.cat([small - 100 * rank, small - 100 * rank + 100])), "padded all-gather"

    rows = torch.arange(16 * 50, dtype=torch.float32).reshape(16, 50) + 100 * rank
    scattered = torch.empty(8, 50, device="tpu")
    dist.reduce_scatter_tensor(scattered, rows.to("tpu"))
    want = (2 * (rows - 100 * rank) + 100)[8 * rank : 8 * (rank + 1)]
    assert torch.equal(scattered.cpu(), want), "unaligned reduce-scatter"

    loss = torch.tensor(1.5 + rank, device="tpu")
    dist.all_reduce(loss)
    assert loss.item() == 4.0, f"scalar all-reduce: {loss.item()}"

    peak = small.to("tpu")
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    assert torch.equal(peak.cpu(), small - 100 * rank + 100), "max all-reduce"

    # A decode-sized all-reduce (one tile row of BF16): ttnn's direct exchange, into its program's own scratch.
    row = (torch.arange(4096, dtype=torch.float32).reshape(1, 4096) % 97 + rank).to(torch.bfloat16)
    reduced = row.to("tpu")
    dist.all_reduce(reduced)
    want = (2 * (row.float() - rank) + 1).to(torch.bfloat16)
    assert torch.equal(reduced.cpu(), want), "direct all-reduce"

    # A padded row wider than 64 KB (a vocabulary's logits): gathered as row-major rows, each split across packets.
    logits = (torch.arange(37984, dtype=torch.float32).reshape(1, 37984) % 113 + rank).to(torch.bfloat16)
    gathered = torch.empty(2, 37984, dtype=torch.bfloat16, device="tpu")
    dist.all_gather_into_tensor(gathered, logits.to("tpu"))
    assert torch.equal(gathered.cpu(), torch.cat([logits - rank, logits - rank + 1])), "wide padded all-gather"

    # One tile each, repeatedly: fewer pages than worker slices, so some worker pairs have nothing to send. They
    # exchange no addresses; an address handshake without data could let an invocation's address arrive before
    # the previous one was taken.
    tile = torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32) + rank
    for _ in range(100):
        gathered = torch.empty(64, 32, device="tpu")
        dist.all_gather_into_tensor(gathered, tile.to("tpu"))
        scattered = torch.empty(32, 32, device="tpu")
        dist.reduce_scatter_tensor(scattered, gathered)
    assert torch.equal(gathered.cpu(), torch.cat([tile - rank, tile - rank + 1])), "repeated one-tile all-gather"
    want = 2 * torch.cat([tile - rank, tile - rank + 1])[32 * rank : 32 * (rank + 1)]
    assert torch.equal(scattered.cpu(), want), "repeated one-tile reduce-scatter"

    # An all-to-all, as DTensor redistributes a tensor sharded on rows to one sharded on columns (TorchTitan's save
    # in Hugging Face's format fuses Qwen3.5's q, k and v projections that way): tt-mlir sends the slices with
    # point-to-point transfers, which take the receiver's buffer address in their handshake.
    rows = (torch.arange(64 * 256, dtype=torch.float32).reshape(64, 256) % 509 + 1000 * rank).to(torch.bfloat16)
    exchanged = torch.empty(64, 256, dtype=torch.bfloat16, device="tpu")
    dist.all_to_all_single(exchanged, rows.to("tpu"))
    sent = [(torch.arange(64 * 256, dtype=torch.float32).reshape(64, 256) % 509 + 1000 * r).to(torch.bfloat16)
            for r in range(2)]
    want = torch.cat([sent[r][32 * rank : 32 * (rank + 1)] for r in range(2)])
    assert torch.equal(exchanged.cpu(), want), "all-to-all"

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    mesh = init_device_mesh("tpu", (2,))
    full = (torch.arange(256 * 512, dtype=torch.float32).reshape(256, 512) % 251).to(torch.bfloat16)
    by_rows = DTensor.from_local(full[128 * rank : 128 * (rank + 1)].to("tpu"), mesh, [Shard(0)])
    by_columns = by_rows.redistribute(mesh, [Shard(1)])
    assert torch.equal(by_columns.to_local().cpu(), full[:, 256 * rank : 256 * (rank + 1)]), "Shard(0) -> Shard(1)"

    # Object collectives send pickled bytes (UINT8), as distributed checkpoints do.
    objects = [None, None]
    dist.all_gather_object(objects, {"rank": rank, "text": "x" * (100 + rank)})
    assert objects == [{"rank": r, "text": "x" * (100 + r)} for r in range(2)], "all_gather_object"
    box = [{"from": rank}]
    dist.broadcast_object_list(box, src=0)
    assert box == [{"from": 0}], f"broadcast_object_list: {box}"
    if held is not None:
        assert held.sum().item() == 7.0 * 3 * 1024 * 1024
    print(f"rank {rank} done", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    distributed.set_tpu_launch_env(nproc_per_node=2)
    torch.multiprocessing.spawn(worker, nprocs=2)
"""

CODE_FOUR = """
import os

import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401
from torch.tpu import distributed


def worker(rank):
    os.environ["RANK"] = os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = os.environ["LOCAL_WORLD_SIZE"] = "4"
    dist.init_process_group("tpu_dist", rank=rank, world_size=4)
    held = None
    if rank % 2:
        held = torch.full((rank, 1024, 1024), 7.0, device="tpu")
        held.sum().item()
    # tt-mlir sends each pair's slice with a point-to-point transfer: every process drives one endpoint of six of the
    # twelve and neither endpoint of the other six.
    sent = [(torch.arange(64 * 256, dtype=torch.float32).reshape(64, 256) % 509 + 1000 * r).to(torch.bfloat16)
            for r in range(4)]
    exchanged = torch.empty(64, 256, dtype=torch.bfloat16, device="tpu")
    for _ in range(2):
        dist.all_to_all_single(exchanged, sent[rank].to("tpu"))
    want = torch.cat([sent[r][16 * rank : 16 * (rank + 1)] for r in range(4)])
    assert torch.equal(exchanged.cpu(), want), "all-to-all"

    # Collectives after the transfers find their peers' semaphores at their own addresses only if every process
    # allocated the transfers' semaphores.
    x = torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64) + rank
    gathered = torch.empty(128, 64, device="tpu")
    dist.all_gather_into_tensor(gathered, x.to("tpu"))
    assert torch.equal(gathered.cpu(), torch.cat([x - rank + r for r in range(4)])), "all-gather"
    summed = x.to("tpu")
    dist.all_reduce(summed)
    assert torch.equal(summed.cpu(), 4 * (x - rank) + 6), "all-reduce"

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    mesh = init_device_mesh("tpu", (4,))
    full = (torch.arange(256 * 512, dtype=torch.float32).reshape(256, 512) % 251).to(torch.bfloat16)
    by_rows = DTensor.from_local(full[64 * rank : 64 * (rank + 1)].to("tpu"), mesh, [Shard(0)])
    by_columns = by_rows.redistribute(mesh, [Shard(1)])
    assert torch.equal(by_columns.to_local().cpu(), full[:, 128 * rank : 128 * (rank + 1)]), "Shard(0) -> Shard(1)"
    if held is not None:
        assert held.sum().item() == 7.0 * rank * 1024 * 1024
    print(f"rank {rank} done", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    distributed.set_tpu_launch_env(nproc_per_node=4)
    torch.multiprocessing.spawn(worker, nprocs=4)
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def chip_count():
    try:
        return sum(path.name.isdigit() for path in pathlib.Path("/dev/tenstorrent").iterdir())
    except OSError:
        return 0


def run_processes(tmp_path, code, processes):
    script = tmp_path / "collectives.py"
    script.write_text(code)
    # Each rank takes its own chip, in a mesh of all of them: not the runner's one chip.
    env = {k: v for k, v in os.environ.items() if k not in ("TT_VISIBLE_DEVICES", "TT_MESH_GRAPH_DESC_PATH")}
    env.update(LIBTT_TPU_COMPAT="1", JAX_PLATFORMS="cpu")
    env.setdefault("MASTER_ADDR", "127.0.0.1")
    env["MASTER_PORT"] = str(free_port())
    result = subprocess.run([sys.executable, str(script)], timeout=600, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    assert all(f"rank {rank} done" in result.stdout for rank in range(processes))


@pytest.mark.skipif(chip_count() < 2, reason="needs two chips")
def test_collectives_with_different_addresses(tmp_path):
    run_processes(tmp_path, CODE, 2)


@pytest.mark.skipif(chip_count() < 4, reason="needs four chips")
def test_transfers_between_other_processes(tmp_path):
    run_processes(tmp_path, CODE_FOUR, 4)
