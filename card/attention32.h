#pragma once

#include <optional>

#include "mlx/array.h"

namespace mlx::core {

// Attention in 32 bits, without the table of all scores
bool supports_attention32(const array& q, const array& k, const array& v, bool causal);
void attention32(array q, array k, array v, float scale, array& o, bool causal, const std::optional<array>& mask, Stream s);

} // namespace mlx::core
