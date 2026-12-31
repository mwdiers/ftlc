// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#include "ir/builder.h"
#include "ir/passes.h"
#include "ir/util.h"
#include "ir/x86_vops.h"

namespace Ftl::IR {

// -ffp-contract=fast: a * b + c, c + a * b and c - a * b (arm64: a * b - c too) become one instruction that rounds once.
// Runs after the vectorizers, which know sums and products.
bool merge_multiply_adds(Function& f) {
    if (f.is_runtime || f.c_runtime || f.exact_products) return false;
    auto lanes = [](const Inst* i) { return i->ty == Ty::V2F64 ? Ty::F64 : i->ty == Ty::V128 || i->ty == Ty::V256 ? i->mem : i->ty; };
    auto merges = [&](const Inst* i) {
        if (i->op != Op::FAdd && i->op != Op::FSub) return false;
        if (i->ty == Ty::F64 || i->ty == Ty::F32) return true;
        if (lanes(i) != Ty::F64 && lanes(i) != Ty::F32) return false;
        return target_has_neon ? i->ty == Ty::V2F64 || i->ty == Ty::V128 : target_has_x86_vector_ops && i->ty == Ty::V256;
    };
    if (none_of(f.blocks, [&](const Block* b) { return any_of(b->insts, merges); })) return false;
    InstMap<u32> uses(f);
    for (const Inst* i : insts_of(f))
        for (const Inst* o : i->ops) ++uses[o];
    // s += a * b in a loop: additions take fewer cycles than merged ones, and each waits for the one before.
    auto carried = [](const Inst* c, const Inst* i) {
        auto sum = [&](const Inst* x) { return (x->op == Op::FAdd || x->op == Op::FSub) && x->block == i->block; };
        while (sum(c)) c = c->ops[0];
        if (c->op != Op::Phi || c->block != i->block) return false;
        for (const Inst* next : c->ops) {
            while (next != i && sum(next)) next = next->ops[0];
            if (next == i) return true;
        }
        return false;
    };
    bool any = false;
    for (Block* b : f.blocks)
        for (usize k = 0; k < b->insts.size(); ++k) {
            Inst* i = b->insts[k];
            if (!merges(i)) continue;
            auto product = [&](const Inst* m) {
                return m->op == Op::FMul && m->block == b && m->ty == i->ty && lanes(m) == lanes(i) && usize(m->id) < uses.size()
                    && uses[m] == 1;
            };
            bool vector = i->ty != Ty::F64 && i->ty != Ty::F32, minus = i->op == Op::FSub;
            bool first = !minus || (!vector && target_has_neon); // a * b - c: no gain where it needs a negation of its own
            int side = first && product(i->ops[0]) ? 0 : product(i->ops[1]) ? 1 : -1;
            if (side < 0) continue;
            Inst *m = i->ops[side], *a = m->ops[0], *x = m->ops[1], *c = i->ops[1 - side];
            if (carried(c, i)) continue;
            usize before = b->insts.size();
            auto ib = IRBuilder(f).at_index(b, k);
            auto negated = [&](Inst* v) {
                Inst* n = ib.make(Op::FNeg, i->ty, {v});
                n->mem = i->mem, touch(n);
                return n;
            };
            if (vector && !target_has_neon) {
                constexpr i64 ymm3 = vop_l256 | vop_d256 | vop_x256 | vop_y256;
                set_form(i, Op::VOp, {a, x, c});
                set_imm(i, (minus ? 0xAC : 0xA8) | 1 << vop_map_shift | vop_dst_src | vop_vex | ymm3 | (lanes(i) == Ty::F32 ? 0 : vop_w));
            } else {
                if (minus) (side ? a : c) = negated(side ? a : c);
                set_form(i, Op::FFma, {a, x, c});
            }
            k += b->insts.size() - before;
            any = true;
        }
    return any;
}

}
