"""TorchTPU lexicographic sorts for unique rows."""

import pytest
import torch
import torch_tpu  # noqa: F401


def check_unique(rows):
    kwargs = dict(dim=0, return_inverse=True, return_counts=True)
    actual = torch.unique(rows.to("tpu"), **kwargs)
    torch.testing.assert_close(tuple(t.cpu() for t in actual), torch.unique(rows, **kwargs))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32, torch.bfloat16, torch.float16])
def test_unique_rows_tied_first_column(dtype):
    # Sorting on the first column alone leaves the two equal rows apart.
    check_unique(torch.tensor([[0, 1], [0, 0], [0, 1]], dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.bool, torch.int32, torch.float32])
def test_unique_rows_across_sort_batches(dtype):
    # TorchTPU sorts 16 columns per batch. The final pass over column zero
    # must preserve the order of the other 16.
    rows = torch.ones((12, 17), dtype=dtype)
    rows[1:8:2, -1] = 0
    rows[1:8:3, 1] = 0
    rows[3:10:2, 0] = 0
    rows[10:, -2] = 0
    check_unique(rows)


def test_unique_float_ties():
    # TorchTPU orders NaNs last. Both NaN pairs and signed zeros break ties
    # on the second column.
    rows = torch.tensor([[torch.nan, 2], [-torch.inf, 4], [-0., 3], [0., 2], [torch.inf, 1], [torch.nan, 1]])
    order = torch.tensor([1, 3, 2, 4, 5, 0])
    values, inverse = torch.unique(rows.to("tpu"), dim=0, return_inverse=True)
    torch.testing.assert_close(values.cpu(), rows[order], equal_nan=True)
    torch.testing.assert_close(inverse.cpu(), order.argsort())
