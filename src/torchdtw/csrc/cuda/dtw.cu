#include <Python.h>

#include "../dtw.h"
#include "common.cuh"
#include <limits>
#include <optional>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <tuple>
#include <type_traits>

#ifdef USE_ROCM
#define TORCHDTW_MODULE_NAME "_C_rocm"
#define TORCHDTW_MODULE_INIT PyInit__C_rocm
#else
#define TORCHDTW_MODULE_NAME "_C_cuda"
#define TORCHDTW_MODULE_INIT PyInit__C_cuda
#endif

/* Creates a dummy empty _C_cuda (or _C_rocm) module, imported from Python only when
   PyTorch is built with CUDA (or ROCm). Keeping it separate from _C lets CPU-only builds
   of PyTorch load _C without libtorch_cuda, libtorch_hip or the GPU runtime. */
PyMODINIT_FUNC TORCHDTW_MODULE_INIT(void) {
  static struct PyModuleDef module_def = {
      PyModuleDef_HEAD_INIT,
      TORCHDTW_MODULE_NAME, /* name of module */
      NULL,                 /* module documentation, may be NULL */
      -1,                   /* size of per-interpreter state of the module,
                               or -1 if the module keeps state in global variables. */
      NULL,                 /* methods */
  };
  return PyModule_Create(&module_def);
}

namespace torchdtw {

struct DiagonalDirections {
  uint8_t* data;
  int32_t N;
  int32_t M;

  // Number of cells (i, j) of the N x M grid with i + j < d, in uint32: N + M - 1 <= 65535 bounds it.
  __device__ __forceinline__ uint32_t cells_before(int32_t d) const {
    auto tri = [](int32_t x) { return x > 0 ? static_cast<uint32_t>(x) * static_cast<uint32_t>(x + 1) / 2 : 0u; };
    return tri(d) - tri(d - N) - tri(d - M);
  }
  __device__ __forceinline__ uint32_t index(int32_t i, int32_t j) const {
    const int32_t d = i + j;
    return cells_before(d) + static_cast<uint32_t>(min(d, N - 1) - i);
  }
  __device__ __forceinline__ void store(int32_t i, int32_t j, uint8_t dir) const { data[index(i, j)] = dir; }
  __device__ __forceinline__ uint8_t load(int32_t i, int32_t j) const { return data[index(i, j)]; }
};

template <typename acc_t, typename distances_t> struct HardCell {
  distances_t distances;
  acc_t* cost_alpha; // Last diagonal
  acc_t* cost_beta;  // Second to last diagonal
  acc_t* cost_gamma; // Buffer for the next diagonal
  uint16_t* len_alpha;
  uint16_t* len_beta;
  uint16_t* len_gamma;

  __device__ __forceinline__ void origin() {
    cost_gamma[0] = static_cast<acc_t>(distances[0][0]);
    len_gamma[0] = 1;
  }

  __device__ __forceinline__ void update(int32_t i, int32_t j) {
    update(i, j, [](uint8_t) {});
  }

  template <typename OnParent> __device__ __forceinline__ void update(int32_t i, int32_t j, OnParent&& on_parent) {
    acc_t min_cost;
    uint16_t parent_len;
    uint8_t dir;
    if (i == 0) {
      min_cost = cost_alpha[j - 1];
      parent_len = len_alpha[j - 1];
      dir = 1;
    } else if (j == 0) {
      min_cost = cost_alpha[j];
      parent_len = len_alpha[j];
      dir = 2;
    } else {
      const acc_t c_up = cost_alpha[j];
      const acc_t c_left = cost_alpha[j - 1];
      const acc_t c_diag = cost_beta[j - 1];
      if (c_diag <= c_left && c_diag <= c_up) {
        min_cost = c_diag;
        parent_len = len_beta[j - 1];
        dir = 0;
      } else if (c_left <= c_up) {
        min_cost = c_left;
        parent_len = len_alpha[j - 1];
        dir = 1;
      } else {
        min_cost = c_up;
        parent_len = len_alpha[j];
        dir = 2;
      }
    }
    cost_gamma[j] = static_cast<acc_t>(distances[i][j]) + min_cost;
    len_gamma[j] = static_cast<uint16_t>(parent_len + 1);
    on_parent(dir);
  }

  __device__ __forceinline__ void rotate() {
    acc_t* const cost_temp = cost_beta;
    cost_beta = cost_alpha;
    cost_alpha = cost_gamma;
    cost_gamma = cost_temp;
    uint16_t* const len_temp = len_beta;
    len_beta = len_alpha;
    len_alpha = len_gamma;
    len_gamma = len_temp;
  }
};

template <typename scalar_t, typename index_t, bool global, typename length_t>
__global__ void dtw_kernel(
    PackedTensorAccessor<scalar_t, 2, index_t> out, const PackedTensorAccessor<scalar_t, 4, index_t> distances,
    const Lengths sx, const Lengths sy, bool symmetric, bool normalize, unsigned char* scratch, size_t scratch_stride,
    int64_t x0, int64_t y0) {
  int32_t x, y;
  block_pair(symmetric, false, x0, y0, x, y);
  if (x >= out.size(0) || y >= out.size(1))
    return;
  const PairLengths<length_t> lengths(sx, x, sy, y);
  const int32_t N = lengths.N;
  const int32_t M = lengths.M;
  if (lengths.empty()) {
    if (threadIdx.x == 0) {
      out[x][y] = static_cast<scalar_t>(0);
      if (symmetric)
        out[y][x] = static_cast<scalar_t>(0);
    }
    return;
  }

  using acc_t = torchdtw::acc_t<scalar_t>;
  unsigned char* const smem = block_diagonals<global>(scratch, scratch_stride);
  const int32_t buf_len = static_cast<int32_t>(distances.size(3));
  acc_t* const cost_smem = reinterpret_cast<acc_t*>(smem);
  const size_t len_offset = (3 * static_cast<size_t>(buf_len) * sizeof(acc_t) + 1) & ~static_cast<size_t>(1);
  uint16_t* const len_smem = reinterpret_cast<uint16_t*>(smem + len_offset);
  const auto distances_xy = distances[x][y];
  HardCell<acc_t, decltype(distances_xy)> cell{distances_xy,
                                               cost_smem,
                                               cost_smem + buf_len,
                                               cost_smem + 2 * buf_len,
                                               len_smem,
                                               len_smem + buf_len,
                                               len_smem + 2 * buf_len};
  wavefront(cell, N, M);

  if (threadIdx.x == 0) {
    const scalar_t result = normalize ? normalized_cost<scalar_t>(cell.cost_alpha[M - 1], cell.len_alpha[M - 1])
                                      : static_cast<scalar_t>(cell.cost_alpha[M - 1]);
    out[x][y] = result;
    if (symmetric)
      out[y][x] = result;
  }
}

template <typename acc_t> size_t hard_diagonal_bytes(int64_t s2) {
  const size_t cost_bytes = (3 * static_cast<size_t>(s2) * sizeof(acc_t) + 1) & ~static_cast<size_t>(1);
  return cost_bytes + 3 * static_cast<size_t>(s2) * sizeof(uint16_t);
}

template <typename distances_t>
void dtw_batch_cuda_impl(
    Tensor& out, const Tensor& distances, const Lengths sx, const Lengths sy, bool symmetric, bool normalize,
    const WavefrontLaunch& launch) {
  const torch::stable::accelerator::DeviceGuard device_guard(distances.get_device());
  const DiagonalStorage storage = plan_diagonals(launch.diagonal_bytes);
  const cudaStream_t stream = current_stream();
  const bool typed = sx.data != nullptr && sy.data != nullptr && !launch.needs_64bit;
  const bool int32_lengths = typed && sx.dtype == torch::headeronly::ScalarType::Int;
  const bool int64_lengths = typed && sx.dtype == torch::headeronly::ScalarType::Long;

  launch_wavefront(
      distances,
      storage,
      launch.num_blocks,
      [&](auto global, dim3 grid, size_t smem, unsigned char* scratch, int64_t x0, int64_t y0) {
        constexpr bool kGlobal = decltype(global)::value;
        auto launch_kernel = [&]<typename index_t, typename length_t>() {
          dtw_kernel<distances_t, index_t, kGlobal, length_t><<<grid, launch.num_threads, smem, stream>>>(
              packed_accessor<distances_t, 2, index_t>(out),
              packed_accessor<distances_t, 4, index_t>(distances),
              sx,
              sy,
              symmetric,
              normalize,
              scratch,
              storage.scratch_stride,
              x0,
              y0);
        };
        if constexpr (!kGlobal) {
          if (int32_lengths)
            launch_kernel.template operator()<int32_t, int32_t>();
          else if (int64_lengths)
            launch_kernel.template operator()<int32_t, int64_t>();
          else
            dispatch_index(
                launch.needs_64bit, [&]<typename index_t>() { launch_kernel.template operator()<index_t, void>(); });
        } else {
          dispatch_index(
              launch.needs_64bit, [&]<typename index_t>() { launch_kernel.template operator()<index_t, void>(); });
        }
        check_launch("dtw_kernel");
      });
}

static Tensor dtw_batch_cuda(
    const Tensor& distances, const Tensor* sx, const Tensor* sy, bool paired, bool symmetric, bool normalize) {
  return dtw_batch_op(
      distances,
      sx,
      sy,
      paired,
      symmetric,
      [&]<typename distances_t>(
          Tensor& out,
          const Tensor& pairs,
          torch::headeronly::IntHeaderOnlyArrayRef sizes,
          const Lengths& sx_l,
          const Lengths& sy_l) {
        const int64_t n1 = sizes[0];
        const int64_t n2 = sizes[1];
        const int64_t s1 = sizes[2];
        const int64_t s2 = sizes[3];
        STD_TORCH_CHECK(
            sx_l.data != nullptr || sy_l.data != nullptr || s1 + s2 - 1 <= MAX_PATH_LENGTH,
            "Sum of sequence lengths exceeds the CUDA path-length capacity: s1 + s2 - 1 must not exceed 65535");
        if (n1 == 0 || n2 == 0 || (symmetric && n1 == 1))
          return;
        const size_t diagonal_bytes = hard_diagonal_bytes<torchdtw::acc_t<distances_t>>(s2);
        dtw_batch_cuda_impl<distances_t>(
            out,
            pairs,
            sx_l,
            sy_l,
            symmetric,
            normalize,
            plan_wavefront(pairs, sizes, symmetric, false, diagonal_bytes));
      });
}

Tensor
dtw_batch_lengths_cuda(const Tensor& distances, const Tensor& sx, const Tensor& sy, bool symmetric, bool normalize) {
  return dtw_batch_cuda(distances, &sx, &sy, false, symmetric, normalize);
}

Tensor dtw_batch_optional_lengths_cuda(
    const Tensor& distances, const std::optional<Tensor>& sx, const std::optional<Tensor>& sy, bool symmetric,
    bool normalize) {
  return dtw_batch_cuda(distances, optional_ptr(sx), optional_ptr(sy), false, symmetric, normalize);
}

Tensor dtw_lengths_cuda(const Tensor& distances, const Tensor& sx, const Tensor& sy, bool normalize) {
  return dtw_batch_cuda(distances, &sx, &sy, true, false, normalize);
}

Tensor dtw_optional_lengths_cuda(
    const Tensor& distances, const std::optional<Tensor>& sx, const std::optional<Tensor>& sy, bool normalize) {
  return dtw_batch_cuda(distances, optional_ptr(sx), optional_ptr(sy), true, false, normalize);
}

Tensor dtw_cuda(const Tensor& distances, bool normalize) {
  STD_TORCH_CHECK(distances.dim() == 2, "distances must be a 2D tensor");
  const int64_t N = distances.size(0);
  const int64_t M = distances.size(1);
  const Tensor result =
      dtw_batch_cuda(torch::stable::view(distances, {1, 1, N, M}), nullptr, nullptr, false, false, normalize);
  return torch::stable::view(result, torch::headeronly::IntHeaderOnlyArrayRef());
}

template <typename acc_t, typename distances_t> struct PathCell {
  HardCell<acc_t, distances_t> hard;
  DiagonalDirections directions;

  __device__ __forceinline__ void origin() { hard.origin(); }
  __device__ __forceinline__ void update(int32_t i, int32_t j) {
    hard.update(i, j, [&](uint8_t dir) { directions.store(i, j, dir); });
  }
  __device__ __forceinline__ void rotate() { hard.rotate(); }
};

template <typename scalar_t, typename index_t, bool global, bool global_dirs, typename length_t>
__global__ void dtw_path_kernel(
    bool* path, scalar_t* cost, const PackedTensorAccessor<scalar_t, 4, index_t> distances, const Lengths sx,
    const Lengths sy, bool normalize, unsigned char* scratch, size_t scratch_stride, uint8_t* dirs_scratch,
    size_t diagonal_bytes, int64_t x0) {
  int32_t x, y;
  block_pair(false, false, x0, 0, x, y);
  if (x >= distances.size(0))
    return;
  const PairLengths<length_t> lengths(sx, x, sy, y);
  const int32_t N = lengths.N;
  const int32_t M = lengths.M;
  const int64_t ld = distances.size(3);
  const int64_t cells = static_cast<int64_t>(distances.size(2)) * ld;
  bool* const path_xy = path + static_cast<int64_t>(x) * cells;
  for (int64_t k = threadIdx.x; k < cells; k += blockDim.x)
    path_xy[k] = false;
  if (lengths.empty()) {
    if (threadIdx.x == 0)
      cost[x] = static_cast<scalar_t>(0);
    return;
  }

  using acc_t = torchdtw::acc_t<scalar_t>;
  unsigned char* const smem = block_diagonals<global>(scratch, scratch_stride);
  const int32_t buf_len = static_cast<int32_t>(ld);
  acc_t* const cost_smem = reinterpret_cast<acc_t*>(smem);
  const size_t len_offset = (3 * static_cast<size_t>(buf_len) * sizeof(acc_t) + 1) & ~static_cast<size_t>(1);
  uint16_t* const len_smem = reinterpret_cast<uint16_t*>(smem + len_offset);
  uint8_t* dirs;
  if constexpr (global_dirs) {
    dirs = dirs_scratch + static_cast<size_t>(x) * static_cast<size_t>(cells);
  } else {
    dirs = reinterpret_cast<uint8_t*>(smem + diagonal_bytes);
  }
  const auto distances_xy = distances[x][0];
  PathCell<acc_t, decltype(distances_xy)> cell{{distances_xy,
                                                cost_smem,
                                                cost_smem + buf_len,
                                                cost_smem + 2 * buf_len,
                                                len_smem,
                                                len_smem + buf_len,
                                                len_smem + 2 * buf_len},
                                               {dirs, N, M}};
  wavefront(cell, N, M);

  if (threadIdx.x == 0) {
    const acc_t c = cell.hard.cost_alpha[M - 1];
    cost[x] = normalize ? normalized_cost<scalar_t>(c, cell.hard.len_alpha[M - 1]) : static_cast<scalar_t>(c);
    int32_t i = N - 1;
    int32_t j = M - 1;
    path_xy[i * ld + j] = true;
    while (i > 0 || j > 0) {
      const uint8_t dir = cell.directions.load(i, j);
      i -= dir != 1;
      j -= dir != 2;
      path_xy[i * ld + j] = true;
    }
  }
}

static std::tuple<Tensor, Tensor>
dtw_path_batch_cuda(const Tensor& distances, const Tensor* sx, const Tensor* sy, bool normalize) {
  return dtw_path_op(
      distances,
      sx,
      sy,
      [&]<typename distances_t>(
          Tensor& path,
          Tensor& cost,
          const Tensor& pairs,
          torch::headeronly::IntHeaderOnlyArrayRef sizes,
          const Lengths& sx_l,
          const Lengths& sy_l) {
        const int64_t n = sizes[0];
        const int64_t s1 = sizes[2];
        const int64_t s2 = sizes[3];
        STD_TORCH_CHECK(
            sx_l.data != nullptr || sy_l.data != nullptr || s1 + s2 - 1 <= MAX_PATH_LENGTH,
            "Sum of sequence lengths exceeds the CUDA path-length capacity: s1 + s2 - 1 must not exceed 65535");
        if (n == 0)
          return;
        using acc_t = torchdtw::acc_t<distances_t>;
        const size_t diagonal_bytes = hard_diagonal_bytes<acc_t>(s2);
        const size_t dirs_bytes = static_cast<size_t>(s1) * static_cast<size_t>(s2);
        const bool smem_dirs = diagonal_bytes + dirs_bytes <= MAX_SHARED_BYTES;
        const WavefrontLaunch launch =
            plan_wavefront(pairs, sizes, false, false, smem_dirs ? diagonal_bytes + dirs_bytes : diagonal_bytes);
        const torch::stable::accelerator::DeviceGuard device_guard(distances.get_device());
        const DiagonalStorage storage = plan_diagonals(launch.diagonal_bytes);
        const cudaStream_t stream = current_stream();
        Tensor dirs;
        if (!smem_dirs)
          dirs = torch::stable::new_empty(
              distances, {n * static_cast<int64_t>(dirs_bytes)}, torch::headeronly::ScalarType::Byte);
        uint8_t* const dirs_ptr = smem_dirs ? nullptr : reinterpret_cast<uint8_t*>(dirs.data_ptr());
        const bool typed = sx_l.data != nullptr && sy_l.data != nullptr && !launch.needs_64bit;
        const bool int32_lengths = typed && sx_l.dtype == torch::headeronly::ScalarType::Int;
        const bool int64_lengths = typed && sx_l.dtype == torch::headeronly::ScalarType::Long;
        launch_wavefront(
            pairs,
            storage,
            launch.num_blocks,
            [&](auto global, dim3 grid, size_t smem, unsigned char* scratch, int64_t x0, int64_t) {
              constexpr bool kGlobal = decltype(global)::value;
              auto launch_kernel = [&]<bool kGlobalDirs, typename index_t, typename length_t>() {
                dtw_path_kernel<distances_t, index_t, kGlobal, kGlobalDirs, length_t>
                    <<<grid, launch.num_threads, smem, stream>>>(
                        reinterpret_cast<bool*>(path.data_ptr()),
                        reinterpret_cast<distances_t*>(cost.data_ptr()),
                        packed_accessor<distances_t, 4, index_t>(pairs),
                        sx_l,
                        sy_l,
                        normalize,
                        scratch,
                        storage.scratch_stride,
                        dirs_ptr,
                        diagonal_bytes,
                        x0);
              };
              // Typed lengths only with everything in shared memory, as in dtw_kernel.
              if constexpr (!kGlobal) {
                if (smem_dirs) {
                  if (int32_lengths)
                    launch_kernel.template operator()<false, int32_t, int32_t>();
                  else if (int64_lengths)
                    launch_kernel.template operator()<false, int32_t, int64_t>();
                  else
                    dispatch_index(launch.needs_64bit, [&]<typename index_t>() {
                      launch_kernel.template operator()<false, index_t, void>();
                    });
                  check_launch("dtw_path_kernel");
                  return;
                }
              }
              dispatch_index(launch.needs_64bit, [&]<typename index_t>() {
                launch_kernel.template operator()<true, index_t, void>();
              });
              check_launch("dtw_path_kernel");
            });
      });
}

std::tuple<Tensor, Tensor>
dtw_path_lengths_cuda(const Tensor& distances, const Tensor& sx, const Tensor& sy, bool normalize) {
  return dtw_path_batch_cuda(distances, &sx, &sy, normalize);
}

std::tuple<Tensor, Tensor> dtw_path_optional_lengths_cuda(
    const Tensor& distances, const std::optional<Tensor>& sx, const std::optional<Tensor>& sy, bool normalize) {
  return dtw_path_batch_cuda(distances, optional_ptr(sx), optional_ptr(sy), normalize);
}

std::tuple<Tensor, Tensor> dtw_path_cuda(const Tensor& distances, bool normalize) {
  STD_TORCH_CHECK(distances.dim() == 2, "distances must be a 2D tensor");
  const int64_t N = distances.size(0);
  const int64_t M = distances.size(1);
  auto [path, cost] = dtw_path_batch_cuda(torch::stable::view(distances, {1, N, M}), nullptr, nullptr, normalize);
  return {torch::stable::view(path, {N, M}), torch::stable::view(cost, torch::headeronly::IntHeaderOnlyArrayRef())};
}

STABLE_TORCH_LIBRARY_IMPL(torchdtw, CUDA, m) {
  m.impl("dtw", &TORCH_BOX(dtw_cuda));
  m.impl("dtw.lengths", &TORCH_BOX(dtw_lengths_cuda));
  m.impl("dtw.optional_lengths", &TORCH_BOX(dtw_optional_lengths_cuda));
  m.impl("dtw_batch", &TORCH_BOX(dtw_batch_lengths_cuda));
  m.impl("dtw_batch.optional_lengths", &TORCH_BOX(dtw_batch_optional_lengths_cuda));
  m.impl("dtw_path", &TORCH_BOX(dtw_path_cuda));
  m.impl("dtw_path.lengths", &TORCH_BOX(dtw_path_lengths_cuda));
  m.impl("dtw_path.optional_lengths", &TORCH_BOX(dtw_path_optional_lengths_cuda));
}

} // namespace torchdtw
