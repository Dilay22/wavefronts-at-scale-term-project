#include "alignment.h"

#include <algorithm>
#include <array>
#include <vector>

#include <omp.h>

Result align(std::string_view a, std::string_view b, Scoring scoring) {
    const double start = omp_get_wtime();
    const auto rows = static_cast<std::int64_t>(a.size());
    const auto columns = static_cast<std::int64_t>(b.size());
    std::array<std::vector<int>, 4> diagonals;
    for (auto& diagonal : diagonals) {
        diagonal.resize(a.size() + 1);
    }
    Result result;

    #pragma omp parallel
    {
        Result local;

        for (std::int64_t d = 3; d <= 2 * rows + columns; ++d) {
            const std::int64_t first = d > columns ? (d - columns + 1) / 2 : 1;
            const std::int64_t last = std::min(rows, (d - 1) / 2);
            auto& current = diagonals[d % 4];
            const auto& previous = diagonals[(d - 1) % 4];
            const auto& older = diagonals[(d - 2) % 4];
            const auto& oldest = diagonals[(d - 3) % 4];

            #pragma omp for schedule(static)
            for (std::int64_t i = first; i <= last; ++i) {
                const std::int64_t j = d - 2 * i;
                const auto row = static_cast<std::size_t>(i);
                const auto column = static_cast<std::size_t>(j);
                const int substitution = a[row - 1] == b[column - 1]
                    ? scoring.match : scoring.mismatch;

                // On d=2*i+j: left/upper-right use d-1, above d-2, diagonal d-3.
                const int diagonal = (i == 1 || j == 1) ? 0 : oldest[row - 1];
                const int above = i == 1 ? 0 : older[row - 1];
                const int upper_right = (i == 1 || j == columns) ? 0 : previous[row - 1];
                const int left = j == 1 ? 0 : previous[row];
                const int score = std::max({0, diagonal + substitution,
                                            above + scoring.gap, left + scoring.gap,
                                            upper_right + scoring.gap});
                current[row] = score;
                local.checksum += static_cast<std::uint32_t>(score);

                // A thread's diagonal traversal is not row-major.
                if (score > local.best ||
                    (score == local.best && (row < local.row ||
                     (row == local.row && column < local.column)))) {
                    local.best = score;
                    local.row = row;
                    local.column = column;
                }
            }
            // The implicit omp for barrier makes this diagonal visible to all threads.
        }

        #pragma omp critical
        {
            result.checksum += local.checksum;
            if (local.best > result.best ||
                (local.best == result.best && (local.row < result.row ||
                 (local.row == result.row && local.column < result.column)))) {
                result.best = local.best;
                result.row = local.row;
                result.column = local.column;
            }
        }
    }

    result.seconds = omp_get_wtime() - start;
    return result;
}
