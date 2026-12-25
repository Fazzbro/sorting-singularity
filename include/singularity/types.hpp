#pragma once
// =============================================================================
// Sorting Singularity — Public Core Types (Header-Only, Zero Benchmark Deps)
// =============================================================================

#include <array>
#include <cstdint>
#include <cstring>

namespace singularity {

struct FixedStr16 {
    std::array<char, 16> bytes;

    bool operator<(const FixedStr16& o) const noexcept {
        return std::memcmp(bytes.data(), o.bytes.data(), 16) < 0;
    }
    bool operator>(const FixedStr16& o) const noexcept {
        return std::memcmp(bytes.data(), o.bytes.data(), 16) > 0;
    }
    bool operator==(const FixedStr16& o) const noexcept {
        return std::memcmp(bytes.data(), o.bytes.data(), 16) == 0;
    }
};

template <typename KeyT, typename ValueT>
struct KeyValue {
    KeyT key;
    ValueT value;

    bool operator<(const KeyValue& o) const noexcept { return key < o.key; }
    bool operator>(const KeyValue& o) const noexcept { return key > o.key; }
    bool operator==(const KeyValue& o) const noexcept { return key == o.key && value == o.value; }
};

} // namespace singularity
