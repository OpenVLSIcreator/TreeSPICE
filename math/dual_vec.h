#pragma once
// N-lane vector-mode forward automatic differentiation (Audit #10).
// Evaluates value and N directional derivatives simultaneously, sharing transcendental
// calls (exp, log, sqrt, sin, cos, tanh) across all N lanes.

#include <array>
#include <cmath>
#include <cstddef>

namespace acutesim {

template <class T, size_t N>
struct DualVec {
    T val = T(0);
    std::array<T, N> grad{};

    constexpr DualVec() = default;
    constexpr explicit DualVec(T v) : val(v) {}
    constexpr DualVec(T v, size_t lane, T seed = T(1)) : val(v) {
        if (lane < N) grad[lane] = seed;
    }

    static constexpr DualVec constant(T v) { return DualVec(v); }
    static constexpr DualVec variable(T v, size_t lane) { return DualVec(v, lane, T(1)); }

    DualVec operator-() const {
        DualVec r(-val);
        for (size_t i = 0; i < N; ++i) r.grad[i] = -grad[i];
        return r;
    }
    DualVec& operator+=(const DualVec& b) {
        val += b.val;
        for (size_t i = 0; i < N; ++i) grad[i] += b.grad[i];
        return *this;
    }
    DualVec& operator-=(const DualVec& b) {
        val -= b.val;
        for (size_t i = 0; i < N; ++i) grad[i] -= b.grad[i];
        return *this;
    }
};

template <class T, size_t N>
inline DualVec<T, N> operator+(DualVec<T, N> a, const DualVec<T, N>& b) { return a += b; }
template <class T, size_t N>
inline DualVec<T, N> operator+(DualVec<T, N> a, T b) { a.val += b; return a; }
template <class T, size_t N>
inline DualVec<T, N> operator+(T a, DualVec<T, N> b) { b.val += a; return b; }

template <class T, size_t N>
inline DualVec<T, N> operator-(DualVec<T, N> a, const DualVec<T, N>& b) { return a -= b; }
template <class T, size_t N>
inline DualVec<T, N> operator-(DualVec<T, N> a, T b) { a.val -= b; return a; }
template <class T, size_t N>
inline DualVec<T, N> operator-(T a, const DualVec<T, N>& b) {
    DualVec<T, N> r(a - b.val);
    for (size_t i = 0; i < N; ++i) r.grad[i] = -b.grad[i];
    return r;
}

template <class T, size_t N>
inline DualVec<T, N> operator*(const DualVec<T, N>& a, const DualVec<T, N>& b) {
    DualVec<T, N> r(a.val * b.val);
    for (size_t i = 0; i < N; ++i) r.grad[i] = a.grad[i] * b.val + a.val * b.grad[i];
    return r;
}
template <class T, size_t N>
inline DualVec<T, N> operator*(DualVec<T, N> a, T b) {
    a.val *= b;
    for (size_t i = 0; i < N; ++i) a.grad[i] *= b;
    return a;
}
template <class T, size_t N>
inline DualVec<T, N> operator*(T a, DualVec<T, N> b) { return b * a; }

template <class T, size_t N>
inline DualVec<T, N> operator/(const DualVec<T, N>& a, const DualVec<T, N>& b) {
    const T inv = T(1) / b.val;
    const T q = a.val * inv;
    DualVec<T, N> r(q);
    for (size_t i = 0; i < N; ++i) r.grad[i] = (a.grad[i] - q * b.grad[i]) * inv;
    return r;
}
template <class T, size_t N>
inline DualVec<T, N> operator/(DualVec<T, N> a, T b) {
    const T inv = T(1) / b;
    a.val *= inv;
    for (size_t i = 0; i < N; ++i) a.grad[i] *= inv;
    return a;
}
template <class T, size_t N>
inline DualVec<T, N> operator/(T a, const DualVec<T, N>& b) {
    return DualVec<T, N>::constant(a) / b;
}
template <class T, size_t N>
inline bool operator>(const DualVec<T, N>& a, const DualVec<T, N>& b) { return a.val > b.val; }
template <class T, size_t N>
inline bool operator<(const DualVec<T, N>& a, const DualVec<T, N>& b) { return a.val < b.val; }

template <class T, size_t N>
inline DualVec<T, N> exp(const DualVec<T, N>& a) {
    const T e = std::exp(a.val);
    DualVec<T, N> r(e);
    for (size_t i = 0; i < N; ++i) r.grad[i] = e * a.grad[i];
    return r;
}

template <class T, size_t N>
inline DualVec<T, N> log(const DualVec<T, N>& a) {
    const T inv = T(1) / a.val;
    DualVec<T, N> r(std::log(a.val));
    for (size_t i = 0; i < N; ++i) r.grad[i] = inv * a.grad[i];
    return r;
}

template <class T, size_t N>
inline DualVec<T, N> sqrt(const DualVec<T, N>& a) {
    const T s = std::sqrt(a.val);
    const T d = T(0.5) / s;
    DualVec<T, N> r(s);
    for (size_t i = 0; i < N; ++i) r.grad[i] = d * a.grad[i];
    return r;
}

template <class T, size_t N>
inline DualVec<T, N> sin(const DualVec<T, N>& a) {
    const T s = std::sin(a.val), c = std::cos(a.val);
    DualVec<T, N> r(s);
    for (size_t i = 0; i < N; ++i) r.grad[i] = c * a.grad[i];
    return r;
}

template <class T, size_t N>
inline DualVec<T, N> cos(const DualVec<T, N>& a) {
    const T s = std::sin(a.val), c = std::cos(a.val);
    DualVec<T, N> r(c);
    for (size_t i = 0; i < N; ++i) r.grad[i] = -s * a.grad[i];
    return r;
}

template <class T, size_t N>
inline DualVec<T, N> tanh(const DualVec<T, N>& a) {
    const T t = std::tanh(a.val);
    const T d = T(1) - t * t;
    DualVec<T, N> r(t);
    for (size_t i = 0; i < N; ++i) r.grad[i] = d * a.grad[i];
    return r;
}

}  // namespace acutesim
