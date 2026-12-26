#include "alignment.h"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <omp.h>
namespace {
std::size_t tile_size() {
    const char* text = std::getenv("SW_TILE_SIZE");
    if (!text) return 64;
    char* end = nullptr; errno = 0;
    const unsigned long value = std::strtoul(text, &end, 10);
    if (errno || end == text || *end || value < 1 || value > 4096) {
        std::cerr << "SW_TILE_SIZE must be an integer from 1 to 4096.\n";
        std::exit(1);
    }
    return static_cast<std::size_t>(value);
}
bool better(int score, std::size_t row, std::size_t col, const Result& old) {
    return score > old.best || (score == old.best &&
           (row < old.row || (row == old.row && col < old.column)));
}
}
Result align(std::string_view a, std::string_view b, Scoring scoring) {
    const std::size_t tile = tile_size();
    const double start = omp_get_wtime();
    const std::size_t nr = (a.size() + tile - 1) / tile;
    const std::size_t nc = (b.size() + tile - 1) / tile;
    // Rolling bottom edges per tile column: O(M).
    std::vector<int> top(b.size() + 1, 0);
    // Rolling right edges per tile row, including upper corner: O(N).
    std::vector<int> left(nr * (tile + 1), 0);
    Result result;
    #pragma omp parallel
    {
        Result local;
        // Each thread computes one complete tile using two short rows.
        std::vector<int> previous(std::min(tile, b.size()) + 1, 0);
        std::vector<int> current(previous.size(), 0);
        for (std::size_t d = 0; d < nr + nc - 1; ++d) {
            const auto first = static_cast<std::int64_t>(d >= nc ? d - nc + 1 : 0);
            const auto last = static_cast<std::int64_t>(std::min(d, nr - 1));
            #pragma omp for schedule(static)
            for (std::int64_t r = first; r <= last; ++r) {
                const std::size_t tr = static_cast<std::size_t>(r);
                const std::size_t tc = d - tr;
                const std::size_t i0 = tr * tile + 1, j0 = tc * tile + 1;
                const std::size_t height = std::min(tile, a.size() - i0 + 1);
                const std::size_t width = std::min(tile, b.size() - j0 + 1);
                const std::size_t edge = tr * (tile + 1);
                previous[0] = left[edge];
                for (std::size_t c = 1; c <= width; ++c)
                    previous[c] = top[j0 + c - 1];
                const int upper_right = previous[width];
                for (std::size_t row = 1; row <= height; ++row) {
                    current[0] = left[edge + row];
                    const std::size_t i = i0 + row - 1;
                    for (std::size_t c = 1; c <= width; ++c) {
                        const std::size_t j = j0 + c - 1;
                        const int sub = a[i-1] == b[j-1] ? scoring.match : scoring.mismatch;
                        const int value = std::max({0, previous[c-1] + sub,
                                                   previous[c] + scoring.gap,
                                                   current[c-1] + scoring.gap});
                        current[c] = value;
                        local.checksum += static_cast<std::uint32_t>(value);
                        if (better(value, i, j, local)) {
                            local.best = value; local.row = i; local.column = j;
                        }
                    }
                    left[edge + row] = current[width];
                    previous.swap(current);
                }
                left[edge] = upper_right;
                for (std::size_t c = 1; c <= width; ++c)
                    top[j0 + c - 1] = previous[c];
            }
            // Implicit barrier: complete this tile diagonal before successors.
        }
        #pragma omp critical
        {
            result.checksum += local.checksum;
            if (better(local.best, local.row, local.column, result)) {
                result.best = local.best; result.row = local.row; result.column = local.column;
            }
        }
    }
    result.seconds = omp_get_wtime() - start;
    return result;
}
