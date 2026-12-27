
// Rows sorted by their matrix (card/qmm_runs.cuh)
void qmm_naive_runs(
    const array& x,
    const array& w,
    const array& scales,
    const array& biases,
    const array& rhs_indices,
    array& out,
    int bits,
    int group_size,
    cu::CommandEncoder& encoder) {
  int n = out.shape(-1);
  int k = x.shape(-1);
  int m = out.size() / n;
  int group_count = w.size() / (int64_t(w.shape(-1)) * w.shape(-2));
  bool sm80 = encoder.device().compute_capability_major() >= 8;
  auto cta_tiler = make_cta_tiler(x.itemsize(), cute::ceil_div(m, group_count), group_size, sm80);
  bool has_k_residue = (k % cute::size<2>(cta_tiler)) != 0;

  auto [ctype_x, ctype_q, ctype_s] = get_qmm_cutlass_types(x, bits, QuantizationMode::Affine);
  std::string module_name = fmt::format(
      "qmm_naive_runs_{}_{}_m{}_b{}_g{}",
      has_k_residue ? "residue" : "aligned",
      dtype_to_string(x.dtype()),
      cute::size<0>(cta_tiler),
      bits,
      group_size);
  std::string kernel_name = fmt::format(
      "mlx::core::cu::qmm_naive_runs_kernel<{}, {}, {}, {}, {}, {}, {}>",
      group_size,
      has_k_residue,
      sm80,
      ctype_x,
      ctype_q,
      ctype_s,
      cta_tiler_to_string(cta_tiler));
  cu::JitModule& mod = cu::get_jit_module(encoder.device(), module_name, [&]() {
    return std::make_tuple(false, jit_source_qmm_naive, std::vector{kernel_name});
  });

  dim3 num_blocks{
      uint32_t(cute::ceil_div(m, cute::size<0>(cta_tiler))),
      uint32_t(cute::ceil_div(n, cute::size<1>(cta_tiler)))};
  dim3 block_dims{uint32_t(cute::size(cu::make_tiled_mma(cta_tiler)))};
  auto [sA_layout, sB_layout] = cu::make_smem_layouts(cta_tiler);
  size_t smem_bytes = x.itemsize() * (cute::cosize(sA_layout) + cute::cosize(sB_layout));

  auto kernel = mod.get_kernel(kernel_name, [&](CUfunction kernel) {
    if (smem_bytes > 48000) {
      cuFuncSetAttribute(
          kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes);
    }
  });

  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  encoder.set_input_array(biases);
  encoder.set_input_array(rhs_indices);
  encoder.set_output_array(out);
  encoder.add_kernel_node_ex(
      kernel,
      num_blocks,
      block_dims,
      {},
      smem_bytes,
      gpu_ptr<void>(x),
      gpu_ptr<void>(w),
      gpu_ptr<void>(scales),
      gpu_ptr<void>(biases),
      gpu_ptr<void>(rhs_indices),
      gpu_ptr<void>(out),
      m,
      n,
      k,
      group_count);
}

} // namespace mlx::core
