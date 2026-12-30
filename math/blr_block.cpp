#include "math/blr_block.h"

#include <algorithm>
#include <cmath>

namespace acutesim {

BlrTile compressBlrTile(const double* data, int m, int n, double relTol) {
    BlrTile t;
    t.rows = m;
    t.cols = n;
    if (m <= 0 || n <= 0) {
        t.rank = 0;
        return t;
    }
    const int kMax = std::min(m, n);
    // Max profitable rank: k * (m + n) < m * n.
    const int kLimit = (m * n) / (m + n);
    if (kLimit <= 0) {
        t.dense.assign(data, data + (size_t)m * n);
        return t;
    }

    // Work on a column-major copy for fast column-pivoted Modified Gram-Schmidt (ACA/RRQR style).
    std::vector<double> R((size_t)m * n);
    double frob2 = 0.0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            const double v = data[(size_t)i * n + j];
            R[(size_t)j * m + i] = v;
            frob2 += v * v;
        }
    }
    if (!std::isfinite(frob2)) {
        t.rank = -1;
        t.dense.assign(data, data + (size_t)m * n);
        return t;
    }
    if (!(frob2 > 0.0)) {
        t.rank = 0;
        return t;
    }
    const double target2 = relTol * relTol * frob2;
    std::vector<double> colNorm2(n, 0.0);
    for (int j = 0; j < n; ++j) {
        double s = 0.0;
        for (int i = 0; i < m; ++i) {
            const double v = R[(size_t)j * m + i];
            s += v * v;
        }
        colNorm2[j] = s;
    }

    std::vector<double> Qcols;
    Qcols.reserve((size_t)m * kLimit);
    std::vector<double> Vrows;
    Vrows.reserve((size_t)n * kLimit);

    int rank = 0;
    double rem2 = frob2;
    while (rank < std::min(kMax, kLimit) && rem2 > target2) {
        int piv = 0;
        for (int j = 1; j < n; ++j)
            if (colNorm2[j] > colNorm2[piv]) piv = j;
        const double pn = std::sqrt(colNorm2[piv]);
        if (!(pn > 0.0)) break;

        const size_t qOff = (size_t)rank * m;
        Qcols.resize(qOff + m);
        const double inv = 1.0 / pn;
        for (int i = 0; i < m; ++i) Qcols[qOff + i] = R[(size_t)piv * m + i] * inv;

        const size_t vOff = (size_t)rank * n;
        Vrows.resize(vOff + n);
        rem2 = 0.0;
        for (int j = 0; j < n; ++j) {
            double dot = 0.0;
            for (int i = 0; i < m; ++i) dot += Qcols[qOff + i] * R[(size_t)j * m + i];
            Vrows[vOff + j] = dot;
            double ns = 0.0;
            for (int i = 0; i < m; ++i) {
                R[(size_t)j * m + i] -= dot * Qcols[qOff + i];
                const double rv = R[(size_t)j * m + i];
                ns += rv * rv;
            }
            colNorm2[j] = ns;
            rem2 += ns;
        }
        ++rank;
    }

    if (rem2 > target2) {
        // Did not reach target tolerance within profitable rank -> stay dense.
        t.rank = -1;
        t.dense.assign(data, data + (size_t)m * n);
        return t;
    }

    t.rank = rank;
    t.U.resize((size_t)m * rank);
    for (int i = 0; i < m; ++i)
        for (int k = 0; k < rank; ++k)
            t.U[(size_t)i * rank + k] = Qcols[(size_t)k * m + i];
    t.V = std::move(Vrows);
    return t;
}

BlrMatrix BlrMatrix::fromDense(const double* data, int n, int tileSize, double relTol) {
    BlrMatrix out;
    out.n_ = n;
    out.tileSize_ = std::max(1, tileSize);
    out.grid_ = (n + out.tileSize_ - 1) / out.tileSize_;
    out.tiles_.resize((size_t)out.grid_ * out.grid_);
    std::vector<double> buf;
    for (int bi = 0; bi < out.grid_; ++bi) {
        const int r0 = bi * out.tileSize_;
        const int m = std::min(out.tileSize_, n - r0);
        for (int bj = 0; bj < out.grid_; ++bj) {
            const int c0 = bj * out.tileSize_;
            const int cols = std::min(out.tileSize_, n - c0);
            buf.resize((size_t)m * cols);
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < cols; ++j)
                    buf[(size_t)i * cols + j] = data[(size_t)(r0 + i) * n + (c0 + j)];
            out.tiles_[(size_t)bi * out.grid_ + bj] = compressBlrTile(buf.data(), m, cols, relTol);
        }
    }
    return out;
}

double BlrMatrix::compressionRatio() const {
    if (n_ == 0) return 1.0;
    size_t stored = 0;
    for (const auto& t : tiles_) stored += t.storedDoubles();
    return stored == 0 ? 1.0 : static_cast<double>((size_t)n_ * n_) / static_cast<double>(stored);
}

void BlrMatrix::matvec(const std::vector<double>& x, std::vector<double>& y) const {
    y.assign(n_, 0.0);
    std::vector<double> tmp;
    for (int bi = 0; bi < grid_; ++bi) {
        const int r0 = bi * tileSize_;
        for (int bj = 0; bj < grid_; ++bj) {
            const int c0 = bj * tileSize_;
            const auto& t = tiles_[(size_t)bi * grid_ + bj];
            if (t.rank < 0) {
                for (int i = 0; i < t.rows; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < t.cols; ++j) s += t.dense[(size_t)i * t.cols + j] * x[c0 + j];
                    y[r0 + i] += s;
                }
            } else if (t.rank > 0) {
                tmp.assign(t.rank, 0.0);
                for (int k = 0; k < t.rank; ++k) {
                    double s = 0.0;
                    for (int j = 0; j < t.cols; ++j) s += t.V[(size_t)k * t.cols + j] * x[c0 + j];
                    tmp[k] = s;
                }
                for (int i = 0; i < t.rows; ++i) {
                    double s = 0.0;
                    for (int k = 0; k < t.rank; ++k) s += t.U[(size_t)i * t.rank + k] * tmp[k];
                    y[r0 + i] += s;
                }
            }
        }
    }
}

}  // namespace acutesim
