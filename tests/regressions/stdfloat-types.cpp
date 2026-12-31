// The types of <stdfloat> are distinct types, also with every header and next to the program's own float32_t.
#include <bits/stdc++.h>
#include <stdfloat>
typedef float float32_t;
#ifdef __STDCPP_FLOAT32_T__
static_assert(!std::is_same_v<std::float32_t, float> && !std::is_same_v<std::float64_t, double>);
static_assert(sizeof(std::float32_t) == 4 && sizeof(std::float64_t) == 8);
static_assert(std::is_same_v<decltype(std::float32_t(1)), std::float32_t>);
#endif
static_assert(std::is_same_v<float32_t, float>);
typedef float float32x2_t;
int main() { return float32x2_t(2) == 2 ? 0 : 1; }
