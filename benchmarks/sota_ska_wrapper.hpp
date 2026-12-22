#pragma once
#include <cstddef>
#include <cstdint>

namespace sota_ska {
void sort_i32(int32_t* data, size_t n);
void sort_i64(int64_t* data, size_t n);
void sort_f32(float* data, size_t n);
} // namespace sota_ska
