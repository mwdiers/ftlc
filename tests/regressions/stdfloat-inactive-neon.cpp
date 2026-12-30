// An <arm_neon.h> that is not included here leaves float32_t and float64_t to <stdfloat>.
#include <stdfloat>
#include <type_traits>
#ifdef NEON_IN_THIS_FILE
#include <arm_neon.h>
#endif
#ifdef __STDCPP_FLOAT32_T__ // Clang has no std::float32_t
using namespace std;
static_assert(is_same_v<float32_t, std::float32_t> && !is_same_v<float32_t, float>);
template <class T> static int size(T) { float64_t x = 1; return sizeof(x) + !is_same_v<decltype(x), double>; }
int main() { float32_t x = 2; return x == 2 && size(x) == 9 ? 0 : 1; }
#else
int main() { return 0; }
#endif
