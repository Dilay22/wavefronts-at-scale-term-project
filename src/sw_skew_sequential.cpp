#include "alignment.h"

#include <algorithm>
#include <vector>

#include <omp.h>

Result align(std::string_view a, std::string_view b, Scoring scoring) {
    Result result;
    const double start = omp_get_wtime();
    std::vector<int> previous(b.size() + 1, 0);
    std::vector<int> current(b.size() + 1, 0);

    for (std::size_t i = 1; i <= a.size(); ++i) {
        // Column 0 stays zero in both rows.
        for (std::size_t j = 1; j <= b.size(); ++j) {
            const int substitution = a[i - 1] == b[j - 1] ? scoring.match : scoring.mismatch;
            const int diagonal = previous[j - 1] + substitution;
            const int above = previous[j] + scoring.gap;
            const int left = current[j - 1] + scoring.gap;
            // New dependency: previous row, one column to the right.
            const int upper_right = j < b.size() ? previous[j + 1] + scoring.gap : 0;
            const int score = std::max({0, diagonal, above, left, upper_right});
            current[j] = score;
            result.checksum += static_cast<std::uint32_t>(score);

            // Row-major traversal encounters the required tie winner first.
            if (score > result.best) {
                result.best = score;
                result.row = i;
                result.column = j;
            }
        }
        previous.swap(current);
    }
    result.seconds = omp_get_wtime() - start;
    return result;
}
