// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#if defined(__aarch64__) && defined(__linux__)
// Variable arguments of a C function that assembly called. The C ABI has them in x0-x7 or v0-v7 by type, then on the
// stack. The compiler's stub (asm_variadic_stub) saves the registers below the caller's stack arguments:
//     struct __ftl_asm_args | x0-x7 | stack arguments
// So integers and pointers are one list of 8-byte slots, as FTLC's own callers make it, and are read like any other.
// The list's top byte, which the CPU ignores in addresses, holds 16 + the number of vector registers used so far.
struct __ftl_asm_args {
  long frame[2];
  char* next;  // the list after the argument that __ftl_asm_arg found last
  char* end;   // of the integer registers' slots
  char* done;  // the slots before it have their final layout: a second pass over the list finds it done
  unsigned long mark;  // __FTL_ASM_MARK of the first slot, twice; the stub clears one when the function returns
  unsigned long gathered[16], v[16], unused, mark2;
};
#define __FTL_ASM_MARK(p) (0x9e3779b97f4a7c15UL ^ (unsigned long)(p))
#define __FTL_ASM_SKIP(p) (~__FTL_ASM_MARK(p)) // in a slot that holds no argument
static char* __ftl_asm_slot(char* list) { return (char*)((unsigned long)list << 8 >> 8); }
static struct __ftl_asm_args* __ftl_asm_args_of(char* p) {
  // Stack arguments may have holes, with anything in them that was there before: even an old mark
  for (;; p -= 8) {
    struct __ftl_asm_args* s = (struct __ftl_asm_args*)p - 1;
    if (s->mark2 == __FTL_ASM_MARK(p) && s->mark == s->mark2) return s;
  }
}
static void __ftl_asm_narrow(char* p) { // long double is a double in FTLC
  struct __ftl_f128 q;
  __builtin_memcpy(&q, p, 16);
  *(double*)p = __ftl_f128_to_f64(q);
}
// The address of the list's next argument, of `size` bytes: in `floats` vector registers (-1: one, a long double), or
// in general registers. `wide`: 16-byte alignment. `by_ptr`: FTLC's own callers pass its address.
__attribute__((noinline)) char* __ftl_asm_arg(char* list, int size, int floats, int wide, int by_ptr) {
  int used = (int)((unsigned long)list >> 56) - 16, n = floats < 0 ? 1 : floats;
  if (used < 0) return by_ptr ? *(char**)list : list;
  char *p = __ftl_asm_slot(list), *at;
  struct __ftl_asm_args* s = __ftl_asm_args_of(p);
  int bytes = (size + 7) & ~7;
  if (n && used + n <= 8) {
    at = (char*)(s->gathered + 2 * used);
    for (int i = 0; i < n; i++) __builtin_memcpy(at + i * (size / n), s->v + 2 * (used + i), (unsigned long)(size / n));
    if (floats < 0) __ftl_asm_narrow(at);
    used += n;
  } else if (!n && size > 16) {
    at = *(char**)p;
    p += 8;
  } else if (!n) {
    if (p < s->end) {
      // An argument is not split between registers and stack, and a 16-byte aligned one starts at an even register
      int skip = p < s->done ? *(unsigned long*)p == __FTL_ASM_SKIP(p) : s->end - p < bytes || (wide && (s->end - p) & 8);
      if (skip) *(unsigned long*)p = __FTL_ASM_SKIP(p), p += 8;
    }
    if (wide && p >= s->end) p = (char*)(((unsigned long)p + 15) & ~15UL);
    at = p;
    p += bytes;
  } else {
    used = 8;
    int fresh = p >= s->done;
    if (p >= s->end) {
      if (wide) p = (char*)(((unsigned long)p + 15) & ~15UL);
      at = p;
      p += bytes;
    } else {
      // On the stack, while integers are still to come from registers: move it in front of them
      at = p;
      p += bytes;
      if (fresh) {
        unsigned long t[8];
        int pad = wide && (unsigned long)s->end & 8 ? 8 : 0;
        __builtin_memcpy(t, s->end + pad, (unsigned long)bytes);
        for (char* w = s->end - 8; w >= at; w -= 8) *(unsigned long*)(w + bytes + pad) = *(unsigned long*)w;
        __builtin_memcpy(at, t, (unsigned long)bytes);
        if (pad) *(unsigned long*)p = __FTL_ASM_SKIP(p);
        s->end += bytes + pad;
      }
      if (*(unsigned long*)p == __FTL_ASM_SKIP(p)) p += 8;
    }
    if (fresh && floats < 0) __ftl_asm_narrow(at);
  }
  if (p > s->done) s->done = p;
  s->next = (char*)((unsigned long)p | (unsigned long)(16 + used) << 56);
  return at;
}
__attribute__((noinline)) char* __ftl_asm_next(char* list, long step) {
  return (unsigned long)list >> 56 ? __ftl_asm_args_of(__ftl_asm_slot(list))->next : list + step;
}
static long __ftl_asm_number(const char** f) {
  long n = 0;
  for (; **f >= '0' && **f <= '9'; ++*f) n = n <= 4096 ? n * 10 + (**f - '0') : n;
  return n;
}
// The arguments that printf format `f` names, as FTLC's own callers pass them; to be freed.
char* __ftl_asm_format(const char* f, char* list) {
  long cap = 0, seq = 0, last = 0;
  for (const char* p = f; *p; p++) {
    if (*p == '%' || *p == '*') cap++;
    if (*p >= '1' && *p <= '9') {
      long n = __ftl_asm_number(&p);
      if (*p == '$' && n <= 4096 && n > last) last = n;
      p--;
    }
  }
  cap += last + 1;
  char* flat = (char*)calloc((unsigned long)cap, 9);
  if (!flat) return 0;
  char* kind = flat + 8 * cap; // 1: double, 2: long double
  last = 0;
#define __FTL_ASM_USES(at, k) do { long i_ = (at) ? (at) : ++seq; if (i_ <= cap) { kind[i_ - 1] = (k); if (i_ > last) last = i_; } } while (0)
  while ((f = strchr(f, '%'))) {
    const char* q = ++f;
    long at = __ftl_asm_number(&q), big = 0;
    if (at && *q == '$') f = q + 1;
    else at = 0;
    while (*f && strchr("-+ #'0I", *f)) f++;
    for (int i = 0; i < 2; i++) {
      if (i && *f == '.') f++;
      else if (i) break;
      if (*f == '*') {
        q = ++f;
        long w = __ftl_asm_number(&q);
        if (w && *q == '$') f = q + 1;
        else w = 0;
        __FTL_ASM_USES(w, 0);
      } else __ftl_asm_number(&f);
    }
    while (*f && strchr("hlzZjtLqw", *f)) {
      big = *f == 'L';
      if (*f++ == 'w') {
        f += *f == 'f';
        __ftl_asm_number(&f);
      }
    }
    if (!*f) break;
    if (strchr("fFeEgGaA", *f)) __FTL_ASM_USES(at, big ? 2 : 1);
    else if (strchr("diuxXobBcCsSpn", *f)) __FTL_ASM_USES(at, 0);
    f++;
  }
#undef __FTL_ASM_USES
  for (long k = 0; k < last; k++) {
    int ld = kind[k] == 2;
    char* p = kind[k] ? __ftl_asm_arg(list, ld ? 16 : 8, ld ? -1 : 1, ld, 0) : __ftl_asm_arg(list, 8, 0, 0, 0);
    __builtin_memcpy(flat + 8 * k, p, 8);
    list = __ftl_asm_next(list, 8);
  }
  return flat;
}
#endif
