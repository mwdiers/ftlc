// MIT License, see LICENSE

#pragma once
#include "arch/x64/att_asm.h"

namespace Ftl {

// Assembles AArch64 GNU assembler text, one statement a line. The arguments are those of assemble_att.
// Undefined b/bl targets go to `ext` with kind 'j'.
String assemble_a64(StringView text, String& out, Vec<AsmSymRef>* ext = nullptr,
                    Vec<Pair<String, usize>>* labels = nullptr, usize* align = nullptr, usize* failed_line = nullptr);
// `#` starts a comment only at the start of a statement; elsewhere it marks an immediate and is dropped.
String a64_plain_immediates(StringView text);

}
