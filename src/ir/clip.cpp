// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#include "ir/builder.h"
#include "ir/cfg.h"
#include "ir/passes.h"
#include "ir/util.h"

// Values that are clipped to the range of a narrower type, as in
//     (x + 0x8000) & ~0xFFFF ? (x >> 31) ^ 0x7FFF : x        and        x & ~0xFF ? ~x >> 31 : x
// Both arms often come extended from the narrow type. A store or an extension that reads only the low bits needs no such
// extension, and inside a loop, where the bounds stay in registers, a signed clip is cheaper as a maximum and a minimum.

namespace Ftl::IR {
namespace {

int extended_bits(const Inst* i) {
    return i->op == Op::ZExt8 || i->op == Op::SExt8 ? 8 : i->op == Op::ZExt16 || i->op == Op::SExt16 ? 16 : 0;
}

// The low bits of its k-th operand that an instruction looks at; 64: perhaps all.
int bits_read(const Inst* i, usize k) {
    if (int bits = extended_bits(i)) return bits;
    if (i->op == Op::Store && k == 1 && is_int_ty(i->mem)) return int(ty_size(i->mem)) * 8;
    return 64;
}

struct Clips {
    Function& f;
    Vec<u32> uses{};
    Vec<u8> read{}; // by the id of a select: how many low bits of it anything looks at

    bool run() {
        bool changed = false, any = false;
        for (const Inst* i : insts_of(f)) any |= candidate(i);
        if (!any) return false;
        compute_rpo(f), compute_dominators(f), compute_loop_depth(f);
        count_operand_uses(f, uses);
        read.assign(uses.size(), 0);
        for (const Inst* i : insts_of(f))
            for (usize k = 0; k < i->ops.size(); ++k)
                if (i->ops[k]->op == Op::Select) read[i->ops[k]->id] = u8(max(int(read[i->ops[k]->id]), bits_read(i, k)));
        for (Block* b : f.blocks)
            for (usize k = 0; k < b->insts.size(); ++k) {
                Inst* i = b->insts[k];
                if (!candidate(i) || usize(i->id) >= uses.size() || !uses[i->id]) continue;
                if (b->loop_depth > 0 && signed_clip(i, k)) changed = true;
                else changed |= bare_arms(i, k);
            }
        return changed;
    }

   private:
    static bool candidate(const Inst* i) {
        return i->op == Op::Select && (i->ty == Ty::I32 || i->ty == Ty::I64)
            && any_of(i->ops, [](const Inst* o) { return extended_bits(o) || o->op == Op::Xor || o->op == Op::Sar || o->op == Op::Trunc; });
    }

    // The value whose low bits an arm gives, without the extensions and masks that keep those.
    Inst* without_extension(Inst* arm, int bits) const {
        for (;;) {
            bool keeps = extended_bits(arm) >= bits;
            if (arm->op == Op::And && bits < 64 && arm->ops[1]->is_const()) {
                const u64 low = (u64{1} << bits) - 1;
                keeps = (u64(arm->ops[1]->imm) & low) == low;
            }
            if (!keeps || uses[arm->id] != 1 || arm->ops[0]->ty != arm->ty) return arm;
            arm = arm->ops[0];
        }
    }
    bool bare_arms(Inst* i, usize& k) {
        const int bits = read[i->id];
        bool changed = false;
        for (usize a = 1; a < 3; ++a) {
            Inst *arm = i->ops[a], *x = bits < 64 ? without_extension(arm, bits) : arm;
            // ~x >> n is ~(x >> n), and a select can have the inverse of a register as one of its arms
            if (x->op == Op::Sar && x->ops[1]->is_const() && x->ops[0]->op == Op::Not && usize(x->id) < uses.size() && uses[x->id] == 1) {
                auto ib = IRBuilder(f).at(i->block, k);
                x = ib.make(Op::Not, x->ty, {ib.make(Op::Sar, x->ty, {x->ops[0]->ops[0], x->ops[1]})});
            }
            if (x != arm) set_operand(i, a, x), changed = true;
        }
        return changed;
    }

    // The value that an arm of a clip to n bits gives, if that lies in the range: extensions from n bits and more do nothing.
    static Inst* within(Inst* arm, int n, int bits) {
        while (int e = extended_bits(arm)) {
            bool sign = arm->op == Op::SExt8 || arm->op == Op::SExt16;
            if (e < bits && (!sign || e < n)) break;
            arm = arm->ops[0];
        }
        return arm->op == Op::Trunc && (n < 32 || bits <= 32 || arm->ty == Ty::I32) ? arm->ops[0] : arm;
    }
    bool signed_clip(Inst* i, usize& k) {
        Inst* c = i->ops[0];
        bool when = true;
        if ((c->op == Op::Ne || c->op == Op::Eq) && c->ops[1]->is_const(0)) when = c->op == Op::Ne, c = c->ops[0];
        if (c->op != Op::And || !c->ops[1]->is_const() || c->ops[0]->op != Op::Add || !c->ops[0]->ops[1]->is_const()) return false;
        Inst* x = c->ops[0]->ops[0];
        const Ty t = x->ty;
        const int all = t == Ty::I64 ? 64 : 32;
        const u64 half = u64(c->ops[0]->ops[1]->imm) & (~u64{0} >> (64 - all));
        const int n = half ? std::countr_zero(half) + 1 : 0;
        if (n < 2 || n >= all || half != u64{1} << (n - 1) || c->ops[1]->imm != const_imm(t, -(i64{1} << n))) return false;
        const int bits = read[i->id];
        Inst *out = within(i->ops[when ? 1 : 2], n, bits), *in = within(i->ops[when ? 2 : 1], n, bits);
        const i64 top = (i64{1} << (n - 1)) - 1;
        if (in != x || out->op != Op::Xor || !out->ops[1]->is_const(top) || out->ops[0]->op != Op::Sar || out->ops[0]->ops[0] != x
            || !out->ops[0]->ops[1]->is_const(all - 1) || (i->ty != t && (t != Ty::I64 || i->ty != Ty::I32)))
            return false;
        auto ib = IRBuilder(f).at(i->block, k);
        Inst *low = ib.entry_const(t, -top - 1), *high = ib.entry_const(t, top);
        Inst* y = ib.select(ib.cmp(Op::Sgt, x, low), x, low);
        c = ib.cmp(Op::Slt, y, high);
        if (i->ty == t) set_operands(i, {c, y, high});
        else set_form(i, Op::Trunc, {ib.select(c, y, high)});
        return true;
    }
};

}

bool simplify_clips(Function& f) { return Clips{f}.run(); }

}
