// <arm_neon.h> next to the headers that have std::float32_t and std::float64_t.
#include <bits/stdc++.h>
#include <cmath>
#include <stdfloat>
#include <type_traits>
#if defined(__aarch64__)
#include <arm_neon.h>
static_assert(std::is_same_v<::float32_t, float> && std::is_same_v<::float64_t, double>);
static int pick(float32_t) { return 1; }
static int pick(float64_t) { return 2; }
#ifdef __STDCPP_FLOAT32_T__ // Clang has no std::float32_t
static int pick(std::float32_t) { return 3; }
static int pick(std::float64_t) { return 4; }
static_assert(!std::is_same_v<std::float32_t, float32_t> && std::is_same_v<std::float32_t, decltype(1.0f32)>);
static int own_types() {
    std::float32_t a = 1;
    std::vector<std::float64_t> b(1);
    return pick(a) != 3 || pick(b[0]) != 4 || pick(std::float32_t(1)) != 3 || pick(std::float64_t{1}) != 4;
}
#else
static int own_types() { return 0; }
#endif
int main() {
    float32x4_t v = vdupq_n_f32(std::sqrt(4.0f));
    if (vaddvq_f32(v) != 8 || pick(vaddvq_f32(v)) != 1 || pick(1.0f) != 1 || pick(1.0) != 2) return 1;
    if (own_types()) return 2;
    return std::fmax(1.0, vaddvq_f64(vdupq_n_f64(2))) == 4 ? 0 : 3;
}
#else
int main() { return std::sqrt(4.0f) == 2 ? 0 : 1; }
#endif
