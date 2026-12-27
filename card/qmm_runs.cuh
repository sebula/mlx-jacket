
// Rows sorted by their matrix (gather_qmm with sorted indices): rows that follow each other with the same matrix are one
// product, instead of a block for each row. As qmm_sm80_rhs_kernel, but for everything qmm_naive takes.
template <int GroupSize, bool HasKResidue, bool SM80,
          typename Element, typename Quant, typename Scale, typename CtaTiler>
__global__
__launch_bounds__(decltype(size(make_tiled_mma<SM80, Element>(CtaTiler{})))::value)
void qmm_naive_runs_kernel(
    const Element* A,
    const Quant* B,
    const Scale* S,
    const Element* Z,
    const uint32_t* rhs_indices,
    Element* C,
    int m, int n, int k,
    int group_count) {
  int n_coord = int(blockIdx.y);
  auto cta_tiler = CtaTiler{};
  int first = int(blockIdx.x) * int(size<0>(cta_tiler));
  int rows = cuda::std::min(m - first, int(size<0>(cta_tiler)));

  auto dA = make_stride(k, Int<1>{});
  auto dB = make_matrix_stride<true>(n, k, int64_t(n) * k);
  auto dC = make_stride(n, Int<1>{});
  auto S_layout = make_scales_layout<GroupSize, true>(n, k, group_count);
  Tensor mB_nkl = make_tensor(make_gmem_ptr<Quant>(B), make_shape(n, k, group_count), dB);
  Tensor mS_nkl = make_tensor(make_gmem_ptr(S), S_layout);

  for (int from = 0, to; from < rows; from = to) {
    uint32_t batch = rhs_indices[first + from];
    for (to = from + 1; to < rows && rhs_indices[first + to] == batch; ++to) {
    }
    Tensor mA = make_tensor(make_gmem_ptr(A + int64_t(first + from) * k), make_shape(to - from, k), dA);
    Tensor mC = make_tensor(make_gmem_ptr(C + int64_t(first + from) * n), make_shape(to - from, n), dC);
    Tensor mB = mB_nkl(_,_,batch);
    Tensor mS = mS_nkl(_,_,batch);
    auto cta_coord = make_coord(0, n_coord, _);
    Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X,_1>{});
    Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step< X,_1,_1>{});
    Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1,_1, X>{});
    Tensor gS = local_tile(mS, cta_tiler, cta_coord, Step< X,_1,_1>{});
    auto gZ = [&]() {
      if constexpr (quant_has_bias_v<Quant>) {
        Tensor mZ_nkl = make_tensor(make_gmem_ptr(Z), S_layout);
        Tensor mZ = mZ_nkl(_,_,batch);
        return local_tile(mZ, cta_tiler, cta_coord, Step< X,_1,_1>{});
      } else {
        return gS;
      }
    }();
    qmm_naive_mainloop<true, HasKResidue, SM80>(
        cta_tiler, gA, gB, gS, gZ, gC,
        nullptr,
        to - from,
        n - int(size<1>(cta_tiler)) * n_coord,
        k - size<1>(gA) * size<2>(gA),
        int(threadIdx.x));
  }
}

} // namespace mlx::core::cu
