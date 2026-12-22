// Compiled with /std:c++17 so upstream skarupke/ska_sort.hpp compiles
// unmodified despite its use of C++17 std::result_of.
#include "sota_ska_wrapper.hpp"
#include "ska_sort.hpp"

namespace sota_ska {
void sort_i32(int32_t* data, size_t n) { ska_sort(data, data + n); }
void sort_i64(int64_t* data, size_t n) { ska_sort(data, data + n); }
void sort_f32(float* data, size_t n)   { ska_sort(data, data + n); }
} // namespace sota_ska
