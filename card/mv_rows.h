#pragma once

#include "mlx/backend/cuda/device.h"

namespace mlx::core {

// out = x times w, w's numbers in 16 bits and |ld| from row to row, x's and the result's in 32
void mv_rows(
    const array& x,
    const array& w,
    int64_t ld,
    array& out,
    cu::CommandEncoder& encoder);

} // namespace mlx::core
