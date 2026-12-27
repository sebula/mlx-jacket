#pragma once

#include "mlx/array.h"

namespace mlx::core {

// A convolution in exact 32 bits, as matrix multiplications: false if it would take too many of them
bool conv32(
    const array& in, const array& wt, array& out, const std::vector<int>& strides, const std::vector<int>& padding_lo,
    const std::vector<int>& dilation, const std::vector<int>& input_dilation, int groups, bool flip, Stream s);

} // namespace mlx::core
