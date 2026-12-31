// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#pragma once
#include "support/common.h"

namespace Ftl {

bool att_register(StringView name, int& num, int& cls);
String att_register_name(int num, int size);
struct AsmSymRef {
    String name;
    i64 addend;
    u32 at;
    u32 line;
    char kind;
};
String assemble_att(StringView text, String& out, Vec<AsmSymRef>* ext = nullptr,
                    Vec<Pair<String, usize>>* labels = nullptr, usize* align = nullptr, usize* failed_line = nullptr,
                    const UnorderedSet<String>* exported = nullptr);
// The address of an `exported` label is a reference by name: C may have a pointer to that function.
// With `ext`, `call *` and `jmp *` go to a stub of their register (r11 for memory) and give a reference of kind 'i': it may
// hold a C function pointer, which is an id. x64_call_by_id makes the stubs, and for each id a place for a jump.
constexpr usize x64_by_id_stub_size = 32, x64_by_id_entry_size = 8;
String x64_call_by_id(usize ids);
Vec<StringView> asm_split(StringView s, char c);
bool asm_number(StringView s, i64& v);
// The length of the character constant at s[k], a quote: 'a', '\n' or without the last quote; and its value.
usize asm_character(StringView s, usize k, char& value);
String asm_expand(StringView text, String& out, usize* err_line = nullptr);
int asm_data_width(StringView directive);
// `a-b`, `a-b+n`, `(a-b)>>n` or `(a-b)/n` of two labels, as compilers write jump tables.
struct AsmDifference {
    String plus, minus;
    i64 add = 0;
    int shift = 0;
};
bool asm_difference(StringView s, AsmDifference& d);
StringView asm_trim(StringView s);

}
