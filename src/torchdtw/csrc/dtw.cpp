#include <Python.h>

#include "dtw.h"
#include <algorithm>
#include <limits>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/util/Exception.h>
#include <vector>

// Creates a dummy empty _C module that can be imported from Python.
PyMODINIT_FUNC PyInit__C(void) {
  static struct PyModuleDef module_def = {
      PyModuleDef_HEAD_INIT,
      "_C", /* name of module */
      NULL, /* module documentation, may be NULL */
      -1,   /* size of per-interpreter state of the module,
               or -1 if the module keeps state in global variables. */
      NULL, /* methods */
  };
  return PyModule_Create(&module_def);
}

namespace torchdtw {

template <typename scalar_t, typename acc> struct HardCell {
  PairDistances<scalar_t, acc> distances;

  acc origin() const { return distances(0, 0); }
  acc edge(int64_t i, int64_t j, acc parent) const { return distances(i, j) + parent; }
  acc inner(int64_t i, int64_t j, acc diag, acc left, acc up) const {
    return distances(i, j) + std::min({up, diag, left});
  }
};

template <typename scalar_t, typename acc>
static void compute_dtw_cost(const TensorAccessor<const scalar_t, 2>& distances_a, int64_t N, int64_t M, acc* cost) {
  fill_grid(HardCell<scalar_t, acc>{PairDistances<scalar_t, acc>(distances_a)}, N, M, cost, M);
}

template <typename scalar_t, typename F> static void dispatch_acc(int64_t max_path, const F& f) {
  using acc = acc_t<scalar_t>;
  if constexpr (std::is_integral_v<scalar_t> && sizeof(acc) < sizeof(int64_t)) {
    constexpr int64_t max_abs = std::is_signed_v<scalar_t> ? -static_cast<int64_t>(std::numeric_limits<scalar_t>::min())
                                                           : static_cast<int64_t>(std::numeric_limits<scalar_t>::max());
    if (max_path > std::numeric_limits<acc>::max() / max_abs) {
      f.template operator()<int64_t>();
      return;
    }
  }
  f.template operator()<acc>();
}

template <typename cost_t, typename Visit>
static void trace_dtw_path(const cost_t* cost, int64_t N, int64_t M, Visit&& visit) {
  int64_t i = N - 1;
  int64_t j = M - 1;
  visit(i, j);
  while (i > 0 || j > 0) {
    if (i == 0) {
      j--;
    } else if (j == 0) {
      i--;
    } else {
      const cost_t c_up = cost[(i - 1) * M + j];
      const cost_t c_left = cost[i * M + j - 1];
      const cost_t c_diag = cost[(i - 1) * M + j - 1];
      if (c_diag <= c_left && c_diag <= c_up) {
        i--;
        j--;
      } else if (c_left <= c_up) {
        j--;
      } else {
        i--;
      }
    }
    visit(i, j);
  }
}

template <typename scalar_t, typename acc, bool normalize>
static scalar_t compute_dtw_value(
    const TensorAccessor<const scalar_t, 2>& distances_a, int64_t N, int64_t M, std::vector<acc>& workspace) {
  if (static_cast<int64_t>(workspace.size()) < N * M) {
    workspace.resize(N * M);
  }
  compute_dtw_cost<scalar_t, acc>(distances_a, N, M, workspace.data());
  if constexpr (!normalize)
    return static_cast<scalar_t>(workspace[N * M - 1]);
  int64_t path_len = 0;
  trace_dtw_path(workspace.data(), N, M, [&](int64_t, int64_t) { path_len++; });
  return normalized_cost<scalar_t>(workspace[N * M - 1], path_len);
}

Tensor dtw_cpu(const Tensor& distances, bool normalize) {
  STD_TORCH_CHECK(distances.dim() == 2, "distances must be a 2D tensor");
  const int64_t N = distances.size(0);
  const int64_t M = distances.size(1);
  Tensor out = torch::stable::new_empty(distances, torch::headeronly::IntHeaderOnlyArrayRef());
  dispatch_dtw(distances.scalar_type(), [&]<typename scalar_t>() {
    if (N == 0 || M == 0) { // An empty pair, of cost 0 as in dtw_batch.
      *reinterpret_cast<scalar_t*>(out.data_ptr()) = scalar_t(0);
      return;
    }
    dispatch_acc<scalar_t>(N + M - 1, [&]<typename acc>() {
      thread_local std::vector<acc> cached;
      std::vector<acc> temporary;
      auto& workspace = N * M <= (1 << 20) / static_cast<int64_t>(sizeof(acc)) ? cached : temporary;
      const auto distances_a = accessor<const scalar_t, 2>(distances);
      const scalar_t result = normalize ? compute_dtw_value<scalar_t, acc, true>(distances_a, N, M, workspace)
                                        : compute_dtw_value<scalar_t, acc, false>(distances_a, N, M, workspace);
      *reinterpret_cast<scalar_t*>(out.data_ptr()) = result;
    });
  });
  return out;
}

template <typename scalar_t, typename acc, bool normalize>
static scalar_t compute_dtw_path(
    const TensorAccessor<const scalar_t, 2>& distances_a, int64_t N, int64_t M, std::vector<acc>& workspace, bool* path,
    int64_t rows, int64_t ld) {
  std::fill(path, path + rows * ld, false);
  if (N <= 0 || M <= 0)
    return scalar_t(0);
  if (static_cast<int64_t>(workspace.size()) < N * M)
    workspace.resize(N * M);
  compute_dtw_cost<scalar_t, acc>(distances_a, N, M, workspace.data());
  int64_t path_len = 0;
  trace_dtw_path(workspace.data(), N, M, [&](int64_t i, int64_t j) {
    path[i * ld + j] = true;
    path_len++;
  });
  if constexpr (!normalize)
    return static_cast<scalar_t>(workspace[N * M - 1]);
  return normalized_cost<scalar_t>(workspace[N * M - 1], path_len);
}

std::tuple<Tensor, Tensor> dtw_path_cpu(const Tensor& distances, bool normalize) {
  STD_TORCH_CHECK(distances.dim() == 2, "distances must be a 2D tensor");
  const int64_t N = distances.size(0);
  const int64_t M = distances.size(1);
  Tensor path = torch::stable::new_empty(distances, {N, M}, torch::headeronly::ScalarType::Bool);
  Tensor cost = torch::stable::new_empty(distances, torch::headeronly::IntHeaderOnlyArrayRef());
  dispatch_dtw(distances.scalar_type(), [&]<typename scalar_t>() {
    dispatch_acc<scalar_t>(N + M - 1, [&]<typename acc>() {
      thread_local std::vector<acc> cached;
      std::vector<acc> temporary;
      auto& workspace = N * M <= (1 << 20) / static_cast<int64_t>(sizeof(acc)) ? cached : temporary;
      const auto distances_a = accessor<const scalar_t, 2>(distances);
      bool* const path_data = reinterpret_cast<bool*>(path.data_ptr());
      *reinterpret_cast<scalar_t*>(cost.data_ptr()) =
          normalize ? compute_dtw_path<scalar_t, acc, true>(distances_a, N, M, workspace, path_data, N, M)
                    : compute_dtw_path<scalar_t, acc, false>(distances_a, N, M, workspace, path_data, N, M);
    });
  });
  return {path, cost};
}

template <typename distances_t, typename acc, bool normalize>
static void dtw_path_cpu_impl(
    Tensor& path, Tensor& cost, const Tensor& pairs, torch::headeronly::IntHeaderOnlyArrayRef sizes, const Lengths sx,
    const Lengths sy) {
  check_lengths(sx, sy, sizes[0], sizes[0], sizes[2], sizes[3]);
  const auto distances_a = accessor<const distances_t, 4>(pairs);
  bool* const path_data = reinterpret_cast<bool*>(path.data_ptr());
  distances_t* const cost_data = reinterpret_cast<distances_t*>(cost.data_ptr());
  const int64_t s1 = sizes[2];
  const int64_t s2 = sizes[3];
  parallel_pairs<acc>(sizes[0], 1, false, false, [&](int64_t x, int64_t y, std::vector<acc>& workspace) {
    cost_data[x] = compute_dtw_path<distances_t, acc, normalize>(
        distances_a[x][0], sx[x], sy[sy.pair_index(x, y)], workspace, path_data + x * s1 * s2, s1, s2);
  });
}

static std::tuple<Tensor, Tensor>
dtw_path_batch_cpu(const Tensor& distances, const Tensor* sx, const Tensor* sy, bool normalize) {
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
        dispatch_acc<distances_t>(sizes[2] + sizes[3] - 1, [&]<typename acc>() {
          if (normalize)
            dtw_path_cpu_impl<distances_t, acc, true>(path, cost, pairs, sizes, sx_l, sy_l);
          else
            dtw_path_cpu_impl<distances_t, acc, false>(path, cost, pairs, sizes, sx_l, sy_l);
        });
      });
}

std::tuple<Tensor, Tensor>
dtw_path_lengths_cpu(const Tensor& distances, const Tensor& sx, const Tensor& sy, bool normalize) {
  return dtw_path_batch_cpu(distances, &sx, &sy, normalize);
}

std::tuple<Tensor, Tensor> dtw_path_optional_lengths_cpu(
    const Tensor& distances, const std::optional<Tensor>& sx, const std::optional<Tensor>& sy, bool normalize) {
  return dtw_path_batch_cpu(distances, optional_ptr(sx), optional_ptr(sy), normalize);
}

template <typename distances_t, typename acc, bool normalize>
void dtw_batch_cpu_impl(
    Tensor& out, const Tensor& distances, torch::headeronly::IntHeaderOnlyArrayRef sizes, const Lengths sx,
    const Lengths sy, bool symmetric) {
  check_lengths(sx, sy, sizes[0], sy.paired ? sizes[0] : sizes[1], sizes[2], sizes[3]);
  const auto distances_a = accessor<const distances_t, 4>(distances);
  auto out_a = accessor<distances_t, 2>(out);
  parallel_pairs<acc>(sizes[0], sizes[1], symmetric, false, [&](int64_t x, int64_t y, std::vector<acc>& workspace) {
    const int64_t N = sx[x];
    const int64_t M = sy[sy.pair_index(x, y)];
    const distances_t value = N > 0 && M > 0
                                  ? compute_dtw_value<distances_t, acc, normalize>(distances_a[x][y], N, M, workspace)
                                  : distances_t(0);
    out_a[x][y] = value;
    if (symmetric)
      out_a[y][x] = value;
  });
}

static Tensor dtw_batch_cpu(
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
        dispatch_acc<distances_t>(sizes[2] + sizes[3] - 1, [&]<typename acc>() {
          if (normalize)
            dtw_batch_cpu_impl<distances_t, acc, true>(out, pairs, sizes, sx_l, sy_l, symmetric);
          else
            dtw_batch_cpu_impl<distances_t, acc, false>(out, pairs, sizes, sx_l, sy_l, symmetric);
        });
      });
}

Tensor
dtw_batch_lengths_cpu(const Tensor& distances, const Tensor& sx, const Tensor& sy, bool symmetric, bool normalize) {
  return dtw_batch_cpu(distances, &sx, &sy, false, symmetric, normalize);
}

Tensor dtw_batch_optional_lengths_cpu(
    const Tensor& distances, const std::optional<Tensor>& sx, const std::optional<Tensor>& sy, bool symmetric,
    bool normalize) {
  return dtw_batch_cpu(distances, optional_ptr(sx), optional_ptr(sy), false, symmetric, normalize);
}

Tensor dtw_lengths_cpu(const Tensor& distances, const Tensor& sx, const Tensor& sy, bool normalize) {
  return dtw_batch_cpu(distances, &sx, &sy, true, false, normalize);
}

Tensor dtw_optional_lengths_cpu(
    const Tensor& distances, const std::optional<Tensor>& sx, const std::optional<Tensor>& sy, bool normalize) {
  return dtw_batch_cpu(distances, optional_ptr(sx), optional_ptr(sy), true, false, normalize);
}

STABLE_TORCH_LIBRARY(torchdtw, m) {
  m.def("dtw(Tensor distances, bool normalize=True) -> Tensor");
  m.def("dtw.lengths(Tensor distances, Tensor sx, Tensor sy, bool normalize=True) -> Tensor");
  m.def("dtw.optional_lengths(Tensor distances, Tensor? sx, Tensor? sy, bool normalize=True) -> Tensor");
  m.def("dtw_path(Tensor distances, bool normalize=True) -> (Tensor, Tensor)");
  m.def("dtw_path.lengths(Tensor distances, Tensor sx, Tensor sy, bool normalize=True) -> (Tensor, Tensor)");
  m.def("dtw_path.optional_lengths(Tensor distances, Tensor? sx, Tensor? sy, bool normalize=True) -> (Tensor, Tensor)");
  m.def("dtw_batch(Tensor distances, Tensor sx, Tensor sy, bool symmetric, bool normalize=True) -> Tensor");
  m.def(
      "dtw_batch.optional_lengths(Tensor distances, Tensor? sx, Tensor? sy, bool symmetric, bool normalize=True) -> "
      "Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(torchdtw, CPU, m) {
  m.impl("dtw", &TORCH_BOX(dtw_cpu));
  m.impl("dtw.lengths", &TORCH_BOX(dtw_lengths_cpu));
  m.impl("dtw.optional_lengths", &TORCH_BOX(dtw_optional_lengths_cpu));
  m.impl("dtw_path", &TORCH_BOX(dtw_path_cpu));
  m.impl("dtw_path.lengths", &TORCH_BOX(dtw_path_lengths_cpu));
  m.impl("dtw_path.optional_lengths", &TORCH_BOX(dtw_path_optional_lengths_cpu));
  m.impl("dtw_batch", &TORCH_BOX(dtw_batch_lengths_cpu));
  m.impl("dtw_batch.optional_lengths", &TORCH_BOX(dtw_batch_optional_lengths_cpu));
}

} // namespace torchdtw
