#include "alignment.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <string>
#include <string_view>

constexpr Scoring scoring_by_id[] = {
    {2, -3, -4}, {3, -3, -5}, {2, -2, -4}, {3, -4, -5},
    {2, -4, -3}, {3, -3, -6}, {2, -3, -5}, {3, -4, -6},
};

std::uint32_t fmix32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

char seq_char(std::uint32_t stream, std::uint32_t position) {
    return "ACGT"[fmix32(stream ^ (position * 0x9E3779B9u)) >> 30];
}

std::string make_sequence(std::size_t length, std::uint32_t stream) {
    std::string sequence(length, ' ');
    for (std::size_t index = 0; index < length; ++index) {
        // The specification numbers positions starting at 1.
        sequence[index] = seq_char(stream, static_cast<std::uint32_t>(index + 1));
    }
    return sequence;
}

bool parse_unsigned(std::string_view text, std::uint32_t& value) {
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    return parsed.ec == std::errc{} && parsed.ptr == end;
}

int main(int argc, char* argv[]) {
    std::uint32_t rows = 0;
    std::uint32_t columns = 0;
    std::uint32_t id = 0;
    if (argc != 4 || !parse_unsigned(argv[1], rows) || !parse_unsigned(argv[2], columns)
        || !parse_unsigned(argv[3], id) || rows == 0 || columns == 0) {
        std::cerr << "Usage: " << argv[0] << " <rows> <columns> <id>\n";
        return 1;
    }

    const Scoring scoring = scoring_by_id[id % 8];

    if (std::min(rows, columns) >
        static_cast<std::uint32_t>(std::numeric_limits<int>::max() / scoring.match)) {
        std::cerr << "The maximum possible alignment score exceeds the 32-bit score range.\n";
        return 1;
    }

    try {
        const std::uint32_t seed = 1000u * id + 17u;
        const std::string a = make_sequence(rows, 2u * seed);
        const std::string b = make_sequence(columns, 2u * seed + 1u);
        const Result result = align(a, b, scoring);
        std::cout << "best=" << result.best << " i=" << result.row << " j=" << result.column
                  << " checksum=" << result.checksum << " time=" << std::fixed
                  << std::setprecision(9) << result.seconds << '\n';
    } catch (const std::bad_alloc&) {
        std::cerr << "Insufficient memory for the sequences or score rows.\n";
        return 1;
    }
}
