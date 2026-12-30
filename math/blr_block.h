#pragma once
// Block Low-Rank (BLR) dense-tile compression and matvec (HAL tel-04457278v1, arXiv:2602.14289).
// Uses column-pivoted Modified Gram-Schmidt for rank-revealing truncation without external LAPACK.

#include <cstddef>
#include <vector>

namespace acutesim {

struct BlrTile {
    int rows = 0;
    int cols = 0;
    int rank = -1;            // -1 => stored dense; >= 0 => low-rank U (rows x rank) * V (rank x cols)
    std::vector<double> dense;
    std::vector<double> U;    // row-major rows x rank
    std::vector<double> V;    // row-major rank x cols

    size_t storedDoubles() const {
        return rank < 0 ? dense.size() : (U.size() + V.size());
    }
};

// Compresses a row-major m x n block into a low-rank tile if its numerical rank k satisfies
// k * (m + n) < m * n at relative Frobenius residual threshold relTol.
BlrTile compressBlrTile(const double* data, int m, int n, double relTol = 1e-6);

class BlrMatrix {
public:
    BlrMatrix() = default;
    // Builds a tiled BLR representation of a row-major N x N matrix.
    static BlrMatrix fromDense(const double* data, int n, int tileSize = 64, double relTol = 1e-6);

    int size() const { return n_; }
    int tileSize() const { return tileSize_; }
    double compressionRatio() const;  // dense doubles / stored doubles (>= 1.0 when smaller)
    void matvec(const std::vector<double>& x, std::vector<double>& y) const;

private:
    int n_ = 0;
    int tileSize_ = 64;
    int grid_ = 0;
    std::vector<BlrTile> tiles_;
};

}  // namespace acutesim
