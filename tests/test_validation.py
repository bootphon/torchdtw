"""Input-validation error paths.

The kernels guard their preconditions with STD_TORCH_CHECK, which surfaces as RuntimeError in
Python. None of these were exercised before. Each test triggers exactly one check and matches a
substring of its message.
"""

import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys

import pytest
import torch

from torchdtw import dtw, dtw_batch, dtw_path, soft_dtw
from torchdtw._errors import RankError

from .conftest import assert_equal, make_tensor


def _batch(n: int = 2, m: int = 2, x: int = 3, y: int = 3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d = make_tensor((n, m, x, y), dtype=torch.float32, low=0.0, high=1.0)
    sx = make_tensor((n,), dtype=torch.long, low=1, high=x + 1)
    sy = make_tensor((m,), dtype=torch.long, low=1, high=y + 1)
    return d, sx, sy


@pytest.mark.parametrize(("op", "ndims"), [(dtw, (2, 3)), (dtw_path, (2, 3)), (dtw_batch, (4,))])
def test_dtw_rank_error(op, ndims: tuple[int, ...]) -> None:
    """Dtw / dtw_path / dtw_batch reject distances of the wrong rank in Python, with the RankError of soft-DTW."""
    expected = " or ".join(f"{ndim}D" for ndim in ndims)
    for shape in [(3,), (2, 3, 4), (1, 1, 2, 2), (1, 1, 2, 2, 2)]:
        if len(shape) not in ndims:
            with pytest.raises(RankError, match=f"must be a {expected} tensor, got {len(shape)}D"):
                op(torch.rand(shape))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.requires_gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int32, torch.uint8])
@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0)])
def test_dtw_empty(shape: tuple[int, int], dtype: torch.dtype, device: str) -> None:
    """An empty 2D input is an empty pair: dtw is 0 as in dtw_batch and soft_dtw, and dtw_path all False."""
    d = torch.empty(shape, dtype=dtype, device=device)
    for normalize in (True, False):
        cost = dtw(d, normalize=normalize)
        assert cost.shape == ()
        assert cost.dtype == dtype
        assert cost.device == d.device
        assert_equal(cost, dtw_batch(d[None, None], normalize=normalize)[0, 0])
        assert_equal(cost, torch.zeros((), dtype=dtype, device=device))
    path, path_cost = dtw_path(d)
    assert path.shape == shape
    assert path.dtype == torch.bool
    assert path.device == d.device
    assert_equal(path_cost, cost)
    if dtype.is_floating_point:
        assert_equal(cost, soft_dtw(d).to(dtype))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.requires_gpu)])
@pytest.mark.parametrize("op", [dtw, dtw_path])
def test_dtw_empty_unsupported_dtype(op, device: str) -> None:
    """An empty input of an unsupported dtype is still rejected."""
    with pytest.raises(RuntimeError, match="not implemented"):
        op(torch.empty((0, 3), dtype=torch.bool, device=device))


EMPTY_SHAPES = {"n1 == 0": (0, 0, 3, 4), "s1 == 0": (2, 2, 0, 4), "s2 == 0": (2, 2, 3, 0)}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.requires_gpu)])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("shape", EMPTY_SHAPES.values(), ids=EMPTY_SHAPES.keys())
def test_dtw_batch_empty_inputs(shape: tuple[int, int, int, int], device: str, symmetric: bool) -> None:
    """dtw_batch accepts an empty batch, or empty sequences: every pair is empty, of cost 0."""
    n1, n2, s1, s2 = shape
    d = torch.rand(shape, device=device)
    expected = torch.zeros((n1, n2), device=device)
    sx = torch.full((n1,), min(s1, 2), dtype=torch.int32, device=device)
    sy = torch.full((n2,), min(s2, 2), dtype=torch.int32, device=device)
    for lengths in ((sx, sy), (sx.long(), -sy.long()), (None, None)):
        torch.testing.assert_close(dtw_batch(d, *lengths, symmetric=symmetric), expected, rtol=0, atol=0)


def test_dtw_batch_empty_sequences_length_exceeds_block() -> None:
    """On CPU, dtw_batch rejects positive lengths of empty sequences, which exceed their padded size of 0."""
    d = torch.rand(2, 2, 3, 0)
    with pytest.raises(RuntimeError, match="sy values must not exceed"):
        dtw_batch(d, sy=torch.tensor([1, 0]))


def test_dtw_batch_requires_4d() -> None:
    """dtw_batch rejects distances that are not 4D."""
    _, sx, sy = _batch()
    d = make_tensor((2, 3), dtype=torch.float32, low=0.0, high=1.0)
    with pytest.raises(RuntimeError, match="4D tensor"):
        dtw_batch(d, sx, sy, symmetric=False)


def test_dtw_batch_requires_1d_lengths() -> None:
    """dtw_batch rejects sx/sy that are not 1D."""
    d, _, sy = _batch()
    sx = make_tensor((2, 1), dtype=torch.long, low=1, high=3)
    with pytest.raises(RuntimeError, match="1D tensors"):
        dtw_batch(d, sx, sy, symmetric=False)


def test_dtw_batch_length_size_mismatch() -> None:
    """dtw_batch rejects sx/sy whose sizes do not match the first two dims of distances."""
    d, _, sy = _batch(n=2)
    sx = make_tensor((3,), dtype=torch.long, low=1, high=3)
    with pytest.raises(RuntimeError, match="sizes must match"):
        dtw_batch(d, sx, sy, symmetric=False)


def test_dtw_batch_symmetric_requires_square() -> None:
    """Symmetric dtw_batch requires distances.size(0) == distances.size(1)."""
    d, sx, sy = _batch(n=2, m=3)  # sx/sy sized to pass the size-match check first
    with pytest.raises(RuntimeError, match="symmetric dtw_batch requires"):
        dtw_batch(d, sx, sy, symmetric=True)


def test_dtw_batch_length_dtype_mismatch() -> None:
    """dtw_batch rejects sx and sy with different integer dtypes."""
    d, _, _ = _batch()
    sx = make_tensor((2,), dtype=torch.int32, low=1, high=3)
    sy = make_tensor((2,), dtype=torch.int64, low=1, high=3)
    with pytest.raises(RuntimeError, match="dtype"):
        dtw_batch(d, sx, sy, symmetric=False)


@pytest.mark.parametrize("value", [2**63, 2**63 + 5, 2**64 - 1])
def test_dtw_batch_uint64_length_beyond_int64(value: int) -> None:
    """uint64 lengths >= 2^63, negative as int64, are rejected rather than read as empty pairs."""
    d, _, sy = _batch(x=3)
    sx = torch.tensor([1, value], dtype=torch.uint64)
    with pytest.raises(RuntimeError, match="sx values must not exceed"):
        dtw_batch(d, sx, sy.to(torch.uint64), symmetric=False)
    with pytest.raises(RuntimeError, match="sy values must not exceed"):
        dtw_batch(d, sy=sx)


def test_dtw_batch_length_exceeds_block() -> None:
    """dtw_batch rejects sx values larger than distances.size(2)."""
    d, _, sy = _batch(x=3)
    sx = torch.tensor([5, 1], dtype=torch.long)  # 5 > size(2) == 3
    with pytest.raises(RuntimeError, match="sx values must not exceed"):
        dtw_batch(d, sx, sy, symmetric=False)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.requires_gpu)])
@pytest.mark.parametrize("symmetric", [False, True])
def test_dtw_batch_default_lengths(device: str, symmetric: bool) -> None:
    """Absent sx or sy default to the padded sizes."""
    d = make_tensor((3, 3, 4, 5), dtype=torch.float32, low=0.0, high=1.0, device=device)
    sx = torch.full((3,), 4, device=device)
    sy = torch.full((3,), 5, device=device)
    expected = dtw_batch(d, sx, sy, symmetric=symmetric)
    torch.testing.assert_close(dtw_batch(d, symmetric=symmetric), expected, rtol=0, atol=0)
    torch.testing.assert_close(dtw_batch(d, sx, symmetric=symmetric), expected, rtol=0, atol=0)
    torch.testing.assert_close(dtw_batch(d, sy=sy, symmetric=symmetric), expected, rtol=0, atol=0)


def test_dtw_batch_lengths_must_be_integers() -> None:
    """dtw_batch rejects floating-point sx and sy."""
    d, sx, sy = _batch()
    with pytest.raises(RuntimeError, match="integer dtype"):
        dtw_batch(d, sx.float(), sy.float(), symmetric=False)


@pytest.mark.requires_gpu
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.int16])
@pytest.mark.parametrize("symmetric", [False, True])
def test_dtw_batch_cuda_negative_lengths_are_empty(symmetric: bool, dtype: torch.dtype) -> None:
    """On CUDA, negative lengths are empty, as on CPU, for the kernels specialized for int32/int64 lengths or not."""
    d = make_tensor((3, 3, 4, 4), dtype=torch.float32, low=0.0, high=1.0)
    lengths, empty = torch.tensor([4, -2, 3], dtype=dtype), torch.tensor([4, 0, 3], dtype=dtype)
    expected = dtw_batch(d, empty, empty, symmetric=symmetric)
    out = dtw_batch(d.cuda(), lengths.cuda(), lengths.cuda(), symmetric=symmetric)
    torch.testing.assert_close(out.cpu(), expected)


# Each case runs a CUDA op whose lengths exceed the padded sizes, or the path-length capacity. The resulting device-side assert leaves the CUDA
# context unusable, hence a subprocess per case.
OUT_OF_RANGE_CASES = {
    "dtw_batch int32": "torchdtw.dtw_batch(d, torch.tensor([5, 1], dtype=torch.int32, device='cuda'), s32)",
    "dtw_batch int64": "torchdtw.dtw_batch(d, s64, torch.tensor([1, 5], device='cuda'), symmetric=True)",
    "dtw_batch int16": "torchdtw.dtw_batch(d, torch.tensor([5, 1], dtype=torch.int16, device='cuda'))",
    "dtw_batch s2 == 0": "torchdtw.dtw_batch(d[..., :0], s32, torch.tensor([1, 0], dtype=torch.int32, device='cuda'))",
    "dtw_batch uint64 >= 2^63": "torchdtw.dtw_batch(d, torch.tensor([2**63 + 5, 1], dtype=torch.uint64, device='cuda'))",
    "dtw_batch uint64 2^64 - 1": "torchdtw.dtw_batch(d, sy=torch.tensor([1, 2**64 - 1], dtype=torch.uint64, device='cuda'))",
    "soft_dtw uint64 >= 2^63": "torchdtw.soft_dtw(d[0], torch.tensor([2**63, 1], dtype=torch.uint64, device='cuda'))",
    "soft_dtw_batch uint64 >= 2^63": "torchdtw.soft_dtw_batch(d, None, torch.tensor([1, 2**63], dtype=torch.uint64, "
    "device='cuda'))",
    "dtw_batch path length": "torchdtw.dtw_batch(torch.zeros(1, 1, 1, 70000, device='cuda'), "
    "torch.tensor([1], device='cuda'), torch.tensor([70000], device='cuda'))",
}


@pytest.mark.requires_gpu
@pytest.mark.parametrize("call", OUT_OF_RANGE_CASES.values(), ids=OUT_OF_RANGE_CASES.keys())
def test_cuda_lengths_out_of_range_assert(call: str) -> None:
    """On CUDA, out-of-range lengths trigger a device-side assert, where the CPU backend raises or has no limit."""
    script = f"""
import torch, torchdtw
d = torch.rand(2, 2, 3, 4, device="cuda")
s32 = torch.tensor([3, 3], dtype=torch.int32, device="cuda")
s64 = torch.tensor([3, 3], device="cuda")
{call}
torch.cuda.synchronize()
"""
    # The script is built from the constants above.
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", script], capture_output=True, text=True, check=False, timeout=120
    )
    assert result.returncode != 0
    assert "must not exceed" in result.stdout + result.stderr


@pytest.mark.requires_gpu
def test_dtw_batch_lengths_must_be_cuda() -> None:
    """On CUDA, dtw_batch requires sx/sy to also be on CUDA."""
    d, sx, sy = _batch()
    with pytest.raises(RuntimeError, match="same device"):
        dtw_batch(d.cuda(), sx, sy, symmetric=False)


@pytest.mark.requires_gpu
@pytest.mark.parametrize("op", ["dtw", "dtw_batch"])
def test_cuda_padded_path_length_overflow_without_lengths(op: str) -> None:
    """Without lengths, CUDA rejects padded sizes whose path length exceeds the uint16 capacity on the host."""
    d = torch.zeros((1, 1, 1, 70000), dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="path-length capacity"):
        dtw(d[0, 0]) if op == "dtw" else dtw_batch(d)


@pytest.mark.requires_gpu
def test_dtw_batch_cuda_padding_beyond_path_length_capacity() -> None:
    """With lengths, only the real lengths are bound by the path-length capacity, not the padded sizes."""
    g = torch.Generator().manual_seed(0)
    sx = torch.tensor([8, 5], dtype=torch.int32)
    sy = torch.tensor([3, 40, 1], dtype=torch.int32)
    # s1 + s2 - 1 > 65535; the expanded last dimension keeps the tensor small.
    d = torch.rand((2, 3, 8, 1), generator=g).expand(2, 3, 8, 70000)
    assert_equal(dtw_batch(d.cuda(), sx.cuda(), sy.cuda()).cpu(), dtw_batch(d, sx, sy))


@pytest.mark.requires_gpu
@pytest.mark.parametrize("s2", [3, 2800])  # 2800 float32 columns use the global-memory diagonals
def test_dtw_batch_cuda_beyond_grid_y(s2: int) -> None:
    """CUDA dtw_batch splits distances.size(1) beyond the grid.y limit (65535) over several launches."""
    g = torch.Generator().manual_seed(0)
    n2 = 66000
    d = torch.rand((1, n2, 1, s2), generator=g)
    sx = torch.ones(1, dtype=torch.int32)
    sy = torch.randint(1, s2 + 1, (n2,), generator=g, dtype=torch.int32)
    assert_equal(dtw_batch(d.cuda(), sx.cuda(), sy.cuda()).cpu(), dtw_batch(d, sx, sy))
