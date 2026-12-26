#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

struct Scoring {
    int match;
    int mismatch;
    int gap;
};

struct Result {
    int best = 0;
    std::size_t row = 1;
    std::size_t column = 1;
    std::uint32_t checksum = 0;
    double seconds = 0;
};

Result align(std::string_view a, std::string_view b, Scoring scoring);
