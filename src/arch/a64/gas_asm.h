// MIT License, see LICENSE

#pragma once
#include "arch/x64/att_asm.h"

namespace Ftl {

// Assembles AArch64 GNU assembler text, one statement a line. The arguments are those of assemble_att.
// Undefined b/bl targets go to `ext` with kind 'j'.
String assemble_a64(StringView text, String& out, Vec<AsmSymRef>* ext = nullptr,
                    Vec<Pair<String, usize>>* labels = nullptr, usize* align = nullptr, usize* failed_line = nullptr,
                    const UnorderedSet<String>* exported = nullptr);
// 'i': `blr` or `br` through register `addend`, which may hold a function pointer: a `bl` or `b` to the register's stub
constexpr usize a64_by_id_stub_size = 28;
String a64_call_by_id(usize ids);
// Drops comments, and the `#` of immediates.
// `#` starts a comment only at the start of a statement; elsewhere it marks an immediate and is dropped.
// Apple's assembler takes `;` for the start of a comment and `%%` for what `;` is elsewhere, a separator.
String a64_plain_immediates(StringView text);
// The number of a register named x3, w3, lr, v3, d3, ... (sp: 31), and whether it is a vector register.
bool a64_register(StringView name, int& num, int& fp);
bool a64_logical_immediate(u64 v, bool is64);

}
