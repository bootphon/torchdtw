"""DTW cost and path, with CPU and GPU backends."""

import torch

from ._errors import RankError, SinglePairLengthsError, check_no_cuda_on_windows

__all__ = ["dtw", "dtw_batch", "dtw_path"]


def dtw(
    distances: torch.Tensor,
    sx: torch.Tensor | None = None,
    sy: torch.Tensor | None = None,
    *,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute the DTW cost of a pair of sequences, or of each pair in a batch of independent pairs.

    With 3D ``distances``, only the ``(sx[b], sy[b])`` sub-block of each pair is read.
    For B independent pairs, prefer this to ``dtw_batch`` + ``.diagonal()``, which computes all B^2 pairs, or to a
    loop of 2D calls. Use ``+inf`` to mask forbidden alignments. NaN distances are unsupported: the result is
    unspecified and may differ between the CPU and CUDA backends.

    :param distances: A 2D tensor of shape (N, M) with the pairwise distances between the frames of two sequences,
        or a 3D tensor of shape (B, N, M) for B independent pairs.
    :param sx: An optional 1D integer tensor of shape (B,) with the lengths of the first sequences, at most N.
        Defaults to N. Only with 3D ``distances``.
    :param sy: An optional 1D integer tensor of shape (B,) with the lengths of the second sequences, at most M.
        Defaults to M. Only with 3D ``distances``.
    :param normalize: Whether to divide the cost by the length of the warping path.
    :returns: A scalar tensor with the cost for 2D ``distances``, a 1D tensor of shape (B,) with the costs for 3D
        ones.
    """
    ndim = distances.ndim
    if ndim == 2 and (sx is not None or sy is not None):
        raise SinglePairLengthsError
    if ndim not in {2, 3}:
        raise RankError("2D or 3D", ndim)
    check_no_cuda_on_windows(distances)
    if distances.requires_grad:
        distances = distances.detach()
    if ndim == 2:
        return torch.ops.torchdtw.dtw.default(distances, normalize)
    if sx is not None and sy is not None:
        return torch.ops.torchdtw.dtw.lengths(distances, sx, sy, normalize)
    return torch.ops.torchdtw.dtw.optional_lengths(distances, sx, sy, normalize)


def dtw_path(
    distances: torch.Tensor,
    sx: torch.Tensor | None = None,
    sy: torch.Tensor | None = None,
    *,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the DTW path and cost of a pair of sequences, or of each pair in a batch of independent pairs.

    The ``path`` is a boolean tensor of the same shape as ``distances``, with ``True`` on the cells of the
    warping path. A warping path only moves right, down, or diagonally.
    ``path.nonzero()`` gives the indices ``(i, j)`` of a 2D path, from ``(0, 0)`` to ``(N - 1, M - 1)``,
    and ``(b, i, j)`` for 3D ``distances``, pair after pair. ``path.sum((-2, -1))`` gives the path lengths.
    With 3D ``distances``, only the ``(sx[b], sy[b])`` sub-block of each pair is read.
    Use ``+inf`` to mask forbidden alignments. NaN distances are unsupported and give an unspecified path.

    :param distances: A 2D tensor of shape (N, M) with the pairwise distances between the frames of two sequences,
        or a 3D tensor of shape (B, N, M) for B independent pairs.
    :param sx: An optional 1D integer tensor of shape (B,) with the lengths of the first sequences, at most N.
        Defaults to N. Only with 3D ``distances``.
    :param sy: An optional 1D integer tensor of shape (B,) with the lengths of the second sequences, at most M.
        Defaults to M. Only with 3D ``distances``.
    :param normalize: Whether to divide the cost by the length of the warping path.
    :returns: A tuple ``(path, cost)``: ``path`` is a boolean tensor of the shape of ``distances``, ``False`` beyond
        the lengths and for empty pairs, and ``cost`` is the cost given by ``dtw``.
    """
    ndim = distances.ndim
    if ndim == 2 and (sx is not None or sy is not None):
        raise SinglePairLengthsError
    if ndim not in {2, 3}:
        raise RankError("2D or 3D", ndim)
    check_no_cuda_on_windows(distances)
    if distances.requires_grad:
        distances = distances.detach()
    if ndim == 2:
        return torch.ops.torchdtw.dtw_path.default(distances, normalize)
    if sx is not None and sy is not None:
        return torch.ops.torchdtw.dtw_path.lengths(distances, sx, sy, normalize)
    return torch.ops.torchdtw.dtw_path.optional_lengths(distances, sx, sy, normalize)


def dtw_batch(
    distances: torch.Tensor,
    sx: torch.Tensor | None = None,
    sy: torch.Tensor | None = None,
    *,
    symmetric: bool = False,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute the DTW cost between all pairs of sequences of two batches, on the ``distances`` 4D tensor.

    Only the ``(sx[i], sy[j])`` sub-block of each pair is read, so the padding beyond the sequence lengths is ignored.
    Use ``+inf`` to mask forbidden alignments. NaN distances are unsupported: the result is unspecified and may
    differ between the CPU and CUDA backends.

    :param distances: A 4D tensor of shape (n1, n2, s1, s2) with the pairwise distances between the frames of two
        batches of sequences.
    :param sx: An optional 1D integer tensor of shape (n1,) with the lengths of the first batch, at most s1.
        Defaults to s1.
    :param sy: An optional 1D integer tensor of shape (n2,) with the lengths of the second batch, at most s2.
        Defaults to s2.
    :param symmetric: Whether the two batches are the same: only the pairs ``i < j`` are computed, and mirrored,
        and the diagonal is 0, the cost of a sequence with itself when the distance of a frame to itself is 0.
        Requires ``n1 == n2``.
    :param normalize: Whether to divide each cost by the length of its warping path.
    :returns: A 2D tensor of shape (n1, n2) with the costs.
    """
    if distances.ndim != 4:
        raise RankError("4D", distances.ndim)
    check_no_cuda_on_windows(distances)
    if distances.requires_grad:
        distances = distances.detach()
    if sx is not None and sy is not None:
        return torch.ops.torchdtw.dtw_batch.default(distances, sx, sy, symmetric, normalize)
    return torch.ops.torchdtw.dtw_batch.optional_lengths(distances, sx, sy, symmetric, normalize)


_DISTANCES_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)
_LENGTHS_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint16,
    torch.uint32,
    torch.uint64,
)


def check_lengths_tensors(
    distances: torch.Tensor, sx: torch.Tensor | None, sy: torch.Tensor | None, nx: int, ny: int
) -> None:
    """Check ``sx`` and ``sy`` in a fake kernel, as ``check_lengths_tensors`` in csrc/common.h."""
    for lengths, n in ((sx, nx), (sy, ny)):
        if lengths is not None:
            torch._check(lengths.ndim == 1, lambda: "sx and sy must be 1D tensors")
            torch._check(lengths.shape[0] == n, lambda: "sx and sy sizes must match the batch dimensions of distances")
            torch._check(lengths.dtype in _LENGTHS_DTYPES, lambda: "sx and sy must have an integer dtype")
            torch._check(
                lengths.device == distances.device, lambda: "sx and sy must be on the same device as distances"
            )
    if sx is not None and sy is not None:
        torch._check(sx.dtype == sy.dtype, lambda: "sx and sy dtypes do not match")


@torch.library.register_fake("torchdtw::dtw")
def _(distances: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """Register the FakeTensor kernel for dtw, for compatibility with torch.compile."""
    torch._check(distances.ndim == 2, lambda: "distances must be a 2D tensor")
    torch._check(distances.dtype in _DISTANCES_DTYPES, lambda: f"dtw not implemented for {distances.dtype}")
    return torch.empty((), dtype=distances.dtype, layout=distances.layout, device=distances.device)


@torch.library.register_fake("torchdtw::dtw.lengths")
@torch.library.register_fake("torchdtw::dtw.optional_lengths")
def _(
    distances: torch.Tensor, sx: torch.Tensor | None, sy: torch.Tensor | None, normalize: bool = True
) -> torch.Tensor:
    """Register the FakeTensor kernel for 3D dtw, for compatibility with torch.compile."""
    torch._check(distances.ndim == 3, lambda: "distances must be a 3D tensor")
    torch._check(distances.dtype in _DISTANCES_DTYPES, lambda: f"dtw not implemented for {distances.dtype}")
    check_lengths_tensors(distances, sx, sy, distances.shape[0], distances.shape[0])
    return torch.empty((distances.shape[0],), dtype=distances.dtype, layout=distances.layout, device=distances.device)


@torch.library.register_fake("torchdtw::dtw_path")
def _(distances: torch.Tensor, normalize: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Register the FakeTensor kernel for dtw_path, for compatibility with torch.compile."""
    torch._check(distances.ndim == 2, lambda: "distances must be a 2D tensor")
    torch._check(distances.dtype in _DISTANCES_DTYPES, lambda: f"dtw not implemented for {distances.dtype}")
    path = torch.empty(distances.shape, dtype=torch.bool, device=distances.device)
    return path, torch.empty((), dtype=distances.dtype, device=distances.device)


@torch.library.register_fake("torchdtw::dtw_path.lengths")
@torch.library.register_fake("torchdtw::dtw_path.optional_lengths")
def _(
    distances: torch.Tensor, sx: torch.Tensor | None, sy: torch.Tensor | None, normalize: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Register the FakeTensor kernel for 3D dtw_path, for compatibility with torch.compile."""
    torch._check(distances.ndim == 3, lambda: "distances must be a 3D tensor")
    torch._check(distances.dtype in _DISTANCES_DTYPES, lambda: f"dtw not implemented for {distances.dtype}")
    check_lengths_tensors(distances, sx, sy, distances.shape[0], distances.shape[0])
    path = torch.empty(distances.shape, dtype=torch.bool, device=distances.device)
    return path, torch.empty((distances.shape[0],), dtype=distances.dtype, device=distances.device)


@torch.library.register_fake("torchdtw::dtw_batch")
@torch.library.register_fake("torchdtw::dtw_batch.optional_lengths")
def _(
    distances: torch.Tensor,
    sx: torch.Tensor | None,
    sy: torch.Tensor | None,
    symmetric: bool,
    normalize: bool = True,
) -> torch.Tensor:
    """Register the FakeTensor kernel for dtw_batch, for compatibility with torch.compile."""
    torch._check(distances.ndim == 4, lambda: "distances must be a 4D tensor")
    torch._check(distances.dtype in _DISTANCES_DTYPES, lambda: f"dtw not implemented for {distances.dtype}")
    nx, ny, _, _ = distances.shape
    check_lengths_tensors(distances, sx, sy, nx, ny)
    torch._check(isinstance(symmetric, bool))
    torch._check(
        not symmetric or nx == ny, lambda: "symmetric dtw_batch requires distances.size(0) == distances.size(1)"
    )
    return torch.empty((nx, ny), dtype=distances.dtype, layout=distances.layout, device=distances.device)
