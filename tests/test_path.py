"""Tests for dtw_path.

dtw_path returns ``(path, cost)``: ``path`` a boolean tensor of the shape of ``distances``, true on the warping path,
and ``cost`` the cost of ``dtw``. These tests cover the output contract, that ``path.nonzero()`` is a valid monotonic
warping path matching the independent reference traceback (ties and +inf masks included), that the cost is ``dtw``'s
bit for bit, the batched 3D variant against per-pair 2D calls, and CPU/CUDA parity, the shared and global memory
storage of the CUDA kernel included.
"""

import sys

import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from torchdtw import dtw, dtw_path

from .conftest import HIGH_MINUS_LOW, LOW, assert_equal, make_tensor
from .reference import reference_cost, reference_path

PATH_DIM = st.integers(1, 64)
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.requires_gpu)]
INF = float("inf")
LENGTH_DTYPES = [torch.uint8, torch.int16, torch.int32, torch.int64, torch.uint64]

HAND_PATHS = [
    ([[5.0]], [(0, 0)]),
    ([[1.0, 2.0], [3.0, 4.0]], [(0, 0), (1, 1)]),
    ([[1.0, 2.0, 3.0]], [(0, 0), (0, 1), (0, 2)]),
    ([[1.0], [2.0], [3.0]], [(0, 0), (1, 0), (2, 0)]),
    ([[1.0, 3.0, 3.0], [3.0, 1.0, 3.0], [3.0, 3.0, 1.0]], [(0, 0), (1, 1), (2, 2)]),
]


def reference(d: torch.Tensor) -> torch.Tensor:
    """Reference traceback of ``d``, on the CPU."""
    return torch.tensor(reference_path(reference_cost(d.cpu().double().numpy())), dtype=torch.long)


def indices(d: torch.Tensor) -> torch.Tensor:
    """Indices of the path of the 2D ``d``, on the CPU."""
    return dtw_path(d)[0].nonzero().cpu()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("matrix", "expected"), HAND_PATHS)
def test_dtw_path_hand_examples(matrix: list[list[float]], expected: list[tuple[int, int]], device: str) -> None:
    """dtw_path matches paths computed by hand on tiny matrices."""
    assert_equal(indices(torch.tensor(matrix, dtype=torch.float64, device=device)), torch.tensor(expected))


@pytest.mark.parametrize("device", DEVICES)
@given(x=PATH_DIM, y=PATH_DIM, low=LOW, high_minus_low=HIGH_MINUS_LOW)
def test_dtw_path_contract(x: int, y: int, low: float, high_minus_low: float, device: str) -> None:
    """dtw_path returns a boolean path of the shape of distances, whose cells are a monotonic warping path."""
    d = make_tensor((x, y), dtype=torch.float32, low=low, high=high_minus_low + low, device=device)
    path, cost = dtw_path(d)

    assert path.dtype == torch.bool
    assert path.shape == d.shape
    assert path.device == d.device
    assert cost.dtype == d.dtype
    assert cost.shape == ()
    assert cost.device == d.device

    p = path.nonzero().cpu().numpy()
    assert tuple(p[0]) == (0, 0)
    assert tuple(p[-1]) == (x - 1, y - 1)
    steps = np.diff(p, axis=0)
    # Every move is right, down, or diagonal; no move stays in place or goes backwards.
    allowed = {(0, 1), (1, 0), (1, 1)}
    assert all(tuple(step) in allowed for step in steps)


@pytest.mark.parametrize("device", DEVICES)
@given(x=PATH_DIM, y=PATH_DIM, low=LOW, high_minus_low=HIGH_MINUS_LOW)
def test_dtw_path_matches_reference(x: int, y: int, low: float, high_minus_low: float, device: str) -> None:
    """dtw_path matches the independent reference traceback."""
    d = make_tensor((x, y), dtype=torch.float64, low=low, high=high_minus_low + low, device=device)
    assert_equal(indices(d), reference(d))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("normalize", [True, False])
@given(x=PATH_DIM, y=PATH_DIM, low=LOW, high_minus_low=HIGH_MINUS_LOW)
def test_dtw_path_cost_is_dtw(x: int, y: int, low: float, high_minus_low: float, normalize: bool, device: str) -> None:
    """The cost is dtw's, bit for bit, and the sum of the distances along the path, divided by its length."""
    d = make_tensor((x, y), dtype=torch.float64, low=low, high=high_minus_low + low, device=device)
    path, cost = dtw_path(d, normalize=normalize)
    assert_equal(cost, dtw(d, normalize=normalize))
    along_path = d[path].sum()
    torch.testing.assert_close(cost, along_path / path.sum() if normalize else along_path)


@pytest.mark.parametrize("device", DEVICES)
@given(x=PATH_DIM, y=PATH_DIM, high=st.integers(1, 3))
def test_dtw_path_integer_ties(x: int, y: int, high: int, device: str) -> None:
    """Small integer distances give many tied costs, broken as diag <= left <= up, like the reference."""
    d = torch.randint(0, high + 1, (x, y), dtype=torch.int32, device=device)
    assert_equal(indices(d), reference(d))
    assert_equal(dtw_path(d)[1], dtw(d))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("value", [0.0, 1.0])
@given(x=PATH_DIM, y=PATH_DIM)
def test_dtw_path_constant_ties(x: int, y: int, value: float, device: str) -> None:
    """Constant distances tie everywhere: with 0 every cost is equal, with 1 the diagonal moves are cheaper."""
    d = torch.full((x, y), value, dtype=torch.float32, device=device)
    assert_equal(indices(d), reference(d))


@pytest.mark.parametrize("device", DEVICES)
@given(x=PATH_DIM, y=PATH_DIM, p=st.floats(0.0, 0.5), seed=st.integers(0, 2**31 - 1))
def test_dtw_path_inf_mask(x: int, y: int, p: float, seed: int, device: str) -> None:
    """dtw_path routes around a random +inf mask like the reference, finite path or not."""
    g = torch.Generator().manual_seed(seed)
    d = torch.rand((x, y), generator=g, dtype=torch.float64)
    d = d.masked_fill(torch.rand((x, y), generator=g) < p, INF)
    assert_equal(indices(d.to(device)), reference(d))


@pytest.mark.parametrize("device", DEVICES)
def test_dtw_path_noncontiguous(device: str) -> None:
    """dtw_path reads strided distances."""
    d = make_tensor((37, 23), dtype=torch.float32, low=0, high=1, device=device, noncontiguous=True)
    assert not d.is_contiguous()
    assert_equal(indices(d), reference(d))
    assert_equal(indices(d.t()), reference(d.t()))


def batch(
    b: int, n: int, m: int, dtype: torch.dtype, lengths_dtype: torch.dtype, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A CPU batch of B pairs, with lengths from 0 to the padded sizes."""
    g = torch.Generator().manual_seed(seed)
    d = (torch.rand((b, n, m), generator=g, dtype=torch.float64) * 10).to(dtype)
    sx = torch.randint(0, n + 1, (b,), generator=g).to(lengths_dtype)
    sy = torch.randint(0, m + 1, (b,), generator=g).to(lengths_dtype)
    return d, sx, sy


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lengths_dtype", LENGTH_DTYPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16])
def test_dtw_path_batch_matches_pairs(dtype: torch.dtype, lengths_dtype: torch.dtype, device: str) -> None:
    """Each pair of a 3D batch is the 2D path of its sub-block, padded with False, and its cost is dtw's."""
    d, sx, sy = batch(9, 13, 11, dtype, lengths_dtype, seed=0)
    d, sx, sy = d.to(device), sx.to(device), sy.to(device)
    for normalize in (True, False):
        path, cost = dtw_path(d, sx, sy, normalize=normalize)
        assert path.shape == d.shape
        assert path.dtype == torch.bool
        assert_equal(cost, dtw(d, sx, sy, normalize=normalize))
        for b in range(d.size(0)):
            n, m = int(sx[b]), int(sy[b])
            expected = torch.zeros(d.shape[1:], dtype=torch.bool, device=device)
            if n > 0 and m > 0:
                expected[:n, :m] = dtw_path(d[b, :n, :m])[0]
            assert_equal(path[b], expected)


@pytest.mark.parametrize("device", DEVICES)
def test_dtw_path_batch_optional_lengths(device: str) -> None:
    """Without sx or sy, the lengths default to the padded sizes, as in dtw."""
    d, sx, sy = batch(4, 9, 7, torch.float32, torch.int64, seed=1)
    d, sx, sy = d.to(device), sx.to(device), sy.to(device)
    n, m = torch.full_like(sx, 9), torch.full_like(sy, 7)
    for args, full in (((None, None), (n, m)), ((sx, None), (sx, m)), ((None, sy), (n, sy))):
        for actual, expected in zip(dtw_path(d, *args), dtw_path(d, *full), strict=True):
            assert_equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, 3, 4), (2, 0, 4), (2, 3, 0)])
def test_dtw_path_batch_empty(shape: tuple[int, int, int], device: str) -> None:
    """An empty batch, or empty sequences: every path is all False, every cost 0."""
    d = torch.rand(shape, device=device)
    path, cost = dtw_path(d)
    assert_equal(path, torch.zeros(shape, dtype=torch.bool, device=device))
    assert_equal(cost, torch.zeros(shape[0], device=device))


@pytest.mark.requires_gpu
@pytest.mark.parametrize(
    ("b", "n", "m", "dtype"),
    [
        (16, 200, 200, torch.float32),  # parents in shared memory, next to the diagonals
        (16, 220, 220, torch.float32),  # parents in global memory, diagonals in shared memory
        (2, 1700, 1650, torch.float64),  # both in global memory
        (16, 64, 64, torch.bfloat16),
    ],
)
def test_dtw_path_cpu_cuda_parity(b: int, n: int, m: int, dtype: torch.dtype) -> None:
    """CPU and CUDA give the same paths and costs, bit for bit, whichever memory holds the CUDA parents."""
    d, sx, sy = batch(b, n, m, dtype, torch.int32, seed=2)
    d[0] = d[0].masked_fill(torch.rand(n, m, generator=torch.Generator().manual_seed(3)) < 0.3, INF)
    for lengths in ((sx, sy), (None, None)):
        cpu = dtw_path(d, *lengths)
        cuda = dtw_path(d.cuda(), *(t.cuda() if t is not None else None for t in lengths))
        assert_equal(cuda[0].cpu(), cpu[0])
        assert_equal(cuda[1].cpu(), cpu[1])


@pytest.mark.parametrize(
    "device",
    [
        # Inductor compiles C++ for the CPU with cl, which is not on the PATH outside a MSVC developer prompt.
        pytest.param("cpu", marks=pytest.mark.skipif(sys.platform == "win32", reason="Inductor needs cl on Windows")),
        pytest.param("cuda", marks=pytest.mark.requires_gpu),
    ],
)
def test_dtw_path_compile(device: str) -> None:
    """dtw_path compiles with fullgraph=True, for 2D and 3D distances."""
    compiled = torch.compile(dtw_path, fullgraph=True)
    d = make_tensor((17, 29), dtype=torch.float32, low=0, high=1, device=device)
    for actual, expected in zip(compiled(d), dtw_path(d), strict=True):
        assert_equal(actual, expected)
    d, sx, sy = batch(5, 17, 29, torch.float32, torch.int32, seed=4)
    d, sx, sy = d.to(device), sx.to(device), sy.to(device)
    for actual, expected in zip(compiled(d, sx, sy), dtw_path(d, sx, sy), strict=True):
        assert_equal(actual, expected)
