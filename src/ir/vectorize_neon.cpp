// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#include "ir/alias.h"
#include "ir/cfg.h"
#include "ir/loop_driver.h"
#include "ir/passes.h"
#include "ir/util.h"

// Integer vectorization for arm64: loops over arrays, and rows of statements that do the same with neighboring elements.
//
// Both become a graph of nodes. A node stands for what one instruction computes in every lane; the lanes are the
// iterations of the loop, or the statements of the row. C computes in int or wider, so each node gets the narrowest lanes
// that still give the right result: from the range of its values, and from the low bits that its users look at. A node
// whose lanes have w bytes takes lanes * w / 16 registers.

namespace Ftl::IR {
namespace {

enum class VKind : u8 {
    Splat, // the same scalar in every lane
    Ramp,  // scalar + lane * step
    Table, // constants
    Load, Add, Sub, Mul, And, Or, Xor, Not, Neg, Shl, Shr, Sar, ShlV, ShrV, SarV,
    Low,  // the low bits of the operand, read as this node's range says
    Cmp,  // all ones or zero, as is every operation on masks
    Select, Min, Max, Abs, AbsDiff, Average,
    Given, // registers that somebody else fills in
};

struct VNode {
    VKind kind;
    Op cmp = Op::Eq;
    bool mask = false;
    bool round = false;
    bool here = false; // a splat of a scalar that the loop computes
    Ty ty = Ty::I32;
    int demand = 0; // low bits that the users look at
    int width = 0;  // bytes of a lane; 0: any
    int users = 0;
    i64 imm = 0; // a shift, or the step of a ramp
    i64 lo = 0, hi = 0;
    Inst* scalar = nullptr;
    VNode* a = nullptr;
    VNode* b = nullptr;
    VNode* c = nullptr;
    Vec<i64> table;
    Vec<Inst*> parts[4]; // by the log2 of the lane's bytes
};

int log2_of(int w) { return std::countr_zero(u32(w)); }
int round_width(int bits) { return bits <= 8 ? 1 : bits <= 16 ? 2 : bits <= 32 ? 4 : 8; }
int bits_of(Ty t) { return t == Ty::I64 ? 64 : 32; }
bool fits_signed(i64 lo, i64 hi, int w) {
    return w == 8 || (lo >= -(i64{1} << (8 * w - 1)) && hi < i64{1} << (8 * w - 1));
}
bool fits_unsigned(i64 lo, i64 hi, int w) { return lo >= 0 && (w == 8 || hi < i64{1} << (8 * w)); }
int width_for(i64 lo, i64 hi) {
    for (int w = 1; w < 8; w *= 2)
        if (fits_signed(lo, hi, w) || fits_unsigned(lo, hi, w)) return w;
    return 8;
}

struct Interval {
    i64 lo, hi;
};
Interval all_of(Ty t) { return t == Ty::I64 ? Interval{INT64_MIN, INT64_MAX} : Interval{INT32_MIN, INT32_MAX}; }
Interval loaded(const Inst* l) {
    if (l->mem == Ty::I8) return l->mem_signed ? Interval{-128, 127} : Interval{0, 255};
    if (l->mem == Ty::I16) return l->mem_signed ? Interval{-32768, 32767} : Interval{0, 65535};
    if (l->mem == Ty::I32 && l->ty == Ty::I64) return l->mem_signed ? Interval{INT32_MIN, INT32_MAX} : Interval{0, 0xFFFFFFFF};
    return all_of(l->ty);
}
Interval range_of(const Inst* i, int depth = 0) {
    if (i->is_const()) return {const_imm(i->ty, i->imm), const_imm(i->ty, i->imm)};
    if (is_compare(i->op)) return {0, 1};
    auto inner = [&](i64 lo, i64 hi) {
        Interval r = depth < 4 ? range_of(i->ops[0], depth + 1) : all_of(i->ops[0]->ty);
        return r.lo >= lo && r.hi <= hi ? r : Interval{lo, hi};
    };
    switch (i->op) {
        case Op::Load: return is_int_ty(i->mem) ? loaded(i) : all_of(i->ty);
        case Op::ZExt8: return inner(0, 255);
        case Op::ZExt16: return inner(0, 65535);
        case Op::SExt8: return inner(-128, 127);
        case Op::SExt16: return inner(-32768, 32767);
        case Op::SExt: return inner(INT32_MIN, INT32_MAX);
        case Op::ZExt: return inner(0, 0xFFFFFFFF);
        case Op::Trunc: return inner(INT32_MIN, INT32_MAX);
        case Op::And:
            if (i->ops[1]->is_const() && i->ops[1]->imm >= 0) return {0, const_imm(i->ty, i->ops[1]->imm)};
            return all_of(i->ty);
        default: return all_of(i->ty);
    }
}

namespace Neon {
constexpr u32 add = 0x4E208400, sub = 0x6E208400, mul = 0x4E209C00, and_ = 0x4E201C00, orr = 0x4EA01C00, eor = 0x6E201C00,
              bsl = 0x6E601C00, cmeq = 0x6E208C00, cmgt = 0x4E203400, cmge = 0x4E203C00, cmhi = 0x6E203400, cmhs = 0x6E203C00,
              smax = 0x4E206400, umax = 0x6E206400, smin = 0x4E206C00, umin = 0x6E206C00, abs = 0x4E20B800, neg = 0x6E20B800,
              not_ = 0x6E205800, sabd = 0x4E207400, uabd = 0x6E207400, uhadd = 0x6E200400, urhadd = 0x6E201400,
              sshl = 0x4E204400, ushl = 0x6E204400, shl_n = 0x4F005400, sshr_n = 0x4F000400, ushr_n = 0x6F000400,
              sxtl = 0x0F00A400, uxtl = 0x2F00A400, xtn = 0x0E212800, uzp1 = 0x4E001800, saddl = 0x0E200000,
              uaddl = 0x2E200000, ssubl = 0x0E202000, usubl = 0x2E202000, smull = 0x0E20C000, umull = 0x2E20C000,
              smlal = 0x0E208000, umlal = 0x2E208000, smlsl = 0x0E20A000, umlsl = 0x2E20A000, sqxtn = 0x0E214800,
              uqxtn = 0x2E214800, sqxtun = 0x2E212800, saddlp = 0x4E202800, uaddlp = 0x6E202800, sadalp = 0x4E206800,
              saddw = 0x0E201000, uaddw = 0x2E201000, ssubw = 0x0E203000, usubw = 0x2E203000, zip1_d = 0x4EC03800,
              uadalp = 0x6E206800, addv = 0x4E31B800, addp_d = 0x5EF1B800, smaxv = 0x4E30A800, umaxv = 0x6E30A800,
              sminv = 0x4E31A800, uminv = 0x6E31A800, high = 0x40000000;
constexpr u32 dup[] = {0x4E010C00, 0x4E020C00, 0x4E040C00, 0x4E080C00};
constexpr u32 umov_s0 = 0x0E043C00, umov_d0 = 0x4E083C00, umov_d1 = 0x4E183C00;
}

// The nodes, and the code for them. A user of it says what the instructions of its lanes are.
class NeonGraph {
   public:
    NeonGraph(Function& f, int lanes) : f_(f), lanes_(lanes) {}
    int lanes() const { return lanes_; }

    VNode* node(VKind k, Ty ty, VNode* a = nullptr, VNode* b = nullptr, VNode* c = nullptr) {
        nodes_.push_back(Unique<VNode>(new VNode{k}));
        VNode* n = nodes_.back().get();
        n->ty = ty, n->a = a, n->b = b, n->c = c;
        return n;
    }
    VNode* splat(Inst* x) {
        for (const auto& n : nodes_)
            if (n->kind == VKind::Splat && (n->scalar == x || (x->is_const() && n->scalar->is_const(x->imm) && n->ty == x->ty)))
                return n.get();
        VNode* n = node(VKind::Splat, x->ty);
        n->scalar = x;
        Interval r = range_of(x);
        n->lo = r.lo, n->hi = r.hi;
        return n;
    }
    VNode* zero_node() { return splat(zero(Ty::I32)); }
    static bool is_const(const VNode* n, i64 v) { return n->kind == VKind::Splat && n->scalar->is_const(v); }

    // A mask as the 0 or 1 that C sees.
    VNode* number(VNode* n) {
        if (!n || !n->mask) return n;
        return ranged(node(VKind::Neg, Ty::I32, n), 0, 1);
    }
    VNode* mask_of(VNode* n) {
        if (!n || n->mask) return n;
        return compare(Op::Ne, n, splat(zero(n->ty)));
    }
    VNode* compare(Op op, VNode* a, VNode* b) {
        if ((op == Op::Eq || op == Op::Ne) && a->mask && is_const(b, 0)) {
            if (op == Op::Ne) return a;
            VNode* n = ranged(node(VKind::Not, Ty::I32, a), -1, 0);
            n->mask = true;
            return n;
        }
        a = number(a), b = number(b);
        VNode* n = ranged(node(VKind::Cmp, Ty::I32, a, b), -1, 0);
        n->cmp = op, n->mask = true;
        return n;
    }
    // op as C computes it. Null: no such operation here.
    VNode* binary(Op op, Ty ty, VNode* a, VNode* b) {
        bool bits = op == Op::And || op == Op::Or || op == Op::Xor;
        if (bits && a->mask && (b->mask || (op == Op::Xor && is_const(b, 1)))) {
            VNode* n = b->mask ? node(op == Op::And ? VKind::And : op == Op::Or ? VKind::Or : VKind::Xor, ty, a, b)
                               : node(VKind::Not, ty, a);
            n->mask = true;
            return ranged(n, -1, 0);
        }
        a = number(a), b = number(b);
        i64 lo = 0, hi = 0;
        bool exact = true;
        switch (op) {
            case Op::Add:
                exact = !__builtin_add_overflow(a->lo, b->lo, &lo) && !__builtin_add_overflow(a->hi, b->hi, &hi);
                return ranged(node(VKind::Add, ty, a, b), lo, hi, exact);
            case Op::Sub:
                exact = !__builtin_sub_overflow(a->lo, b->hi, &lo) && !__builtin_sub_overflow(a->hi, b->lo, &hi);
                return ranged(node(VKind::Sub, ty, a, b), lo, hi, exact);
            case Op::Mul: {
                i64 p[4];
                exact = !__builtin_mul_overflow(a->lo, b->lo, &p[0]) && !__builtin_mul_overflow(a->lo, b->hi, &p[1])
                    && !__builtin_mul_overflow(a->hi, b->lo, &p[2]) && !__builtin_mul_overflow(a->hi, b->hi, &p[3]);
                if (exact) lo = min(min(p[0], p[1]), min(p[2], p[3])), hi = max(max(p[0], p[1]), max(p[2], p[3]));
                return ranged(node(VKind::Mul, ty, a, b), lo, hi, exact);
            }
            case Op::And:
                if (a->lo >= 0 || b->lo >= 0) hi = a->lo < 0 ? b->hi : b->lo < 0 ? a->hi : min(a->hi, b->hi);
                else exact = false;
                return ranged(node(VKind::And, ty, a, b), 0, hi, exact);
            case Op::Or:
            case Op::Xor: {
                int w = width_for(min(a->lo, b->lo), max(a->hi, b->hi)) * 8;
                if (a->lo >= 0 && b->lo >= 0) hi = max(a->hi, b->hi) ? i64(~u64{0} >> std::countl_zero(u64(max(a->hi, b->hi)))) : 0;
                else if (w < 64 && fits_signed(min(a->lo, b->lo), max(a->hi, b->hi), w / 8)) lo = -(i64{1} << (w - 1)), hi = -lo - 1;
                else exact = false;
                return ranged(node(op == Op::Or ? VKind::Or : VKind::Xor, ty, a, b), lo, hi, exact);
            }
            case Op::Shl:
            case Op::Shr:
            case Op::Sar: return shift(op, ty, a, b);
            default: return nullptr;
        }
    }
    VNode* negated(Ty ty, VNode* a) {
        a = number(a);
        return ranged(node(VKind::Neg, ty, a), a->lo == INT64_MIN ? 0 : -a->hi, a->lo == INT64_MIN ? 0 : -a->lo, a->lo != INT64_MIN);
    }
    VNode* inverted(Ty ty, VNode* a) {
        a = number(a);
        return ranged(node(VKind::Not, ty, a), ~a->hi, ~a->lo);
    }
    // The low bits of a value, extended again.
    VNode* low(Ty ty, VNode* a, int bits, bool sign) {
        a = number(a);
        i64 lo = sign ? -(i64{1} << (bits - 1)) : 0, hi = sign ? -lo - 1 : (i64{1} << bits) - 1;
        if (a->lo >= lo && a->hi <= hi) lo = a->lo, hi = a->hi;
        return ranged(node(VKind::Low, ty, a), lo, hi);
    }
    VNode* minmax(bool is_max, bool uns, Ty ty, VNode* a, VNode* b) {
        a = number(a), b = number(b);
        if (uns && (a->lo < 0 || b->lo < 0)) return nullptr;
        return is_max ? ranged(node(VKind::Max, ty, a, b), max(a->lo, b->lo), max(a->hi, b->hi))
                      : ranged(node(VKind::Min, ty, a, b), min(a->lo, b->lo), min(a->hi, b->hi));
    }
    VNode* bounded(Ty ty, VNode* a, i64 lo, i64 hi) {
        a = number(a);
        auto bound = [&](i64 v) { return splat(IRBuilder(f_).at_index(f_.blocks[0], 0).constant(ty, v)); };
        if (a->lo < lo) a = minmax(true, false, ty, a, bound(lo));
        return a->hi > hi ? minmax(false, false, ty, a, bound(hi)) : a;
    }
    VNode* absolute(Ty ty, VNode* a) {
        a = number(a);
        if (a->lo == all_of(ty).lo) return ranged(node(VKind::Abs, ty, a), 0, 0, false);
        i64 hi = max(a->lo < 0 ? -a->lo : a->lo, a->hi < 0 ? -a->hi : a->hi);
        if (a->kind == VKind::Sub) {
            const VNode *x = a->a, *y = a->b;
            i64 lo2 = min(x->lo, y->lo), hi2 = max(x->hi, y->hi);
            int w = width_for(lo2, hi2);
            if (w < 8)
                return ranged(node(VKind::AbsDiff, ty, a->a, a->b), 0, hi);
        }
        return ranged(node(VKind::Abs, ty, a), 0, hi);
    }
    VNode* select(Ty ty, VNode* c, VNode* t, VNode* e) {
        c = mask_of(c), t = number(t), e = number(e);
        if (c->kind == VKind::Not) c = c->a, swap(t, e);
        return ranged(node(VKind::Select, ty, c, t, e), min(t->lo, e->lo), max(t->hi, e->hi));
    }

    // Says that a user looks at all of the node, or at its low bits.
    void use(VNode* n, int bits = 64) { n->demand = max(n->demand, min(bits, bits_of(n->ty))), ++n->users; }

    // Chooses the lanes' widths, after use() for the roots. False: something has no instruction.
    bool choose_widths() {
        for (usize k = nodes_.size(); k-- > 0;) { // users come after what they use
            VNode* n = nodes_[k].get();
            if (!n->users) continue;
            int d = n->demand, all = bits_of(n->ty);
            switch (n->kind) {
                case VKind::Splat:
                case VKind::Ramp:
                case VKind::Table:
                case VKind::Given:
                case VKind::Load: break;
                case VKind::Cmp:
                case VKind::Min:
                case VKind::Max:
                case VKind::Abs:
                case VKind::AbsDiff:
                case VKind::Average: use(n->a), n->b ? use(n->b) : void(); break;
                case VKind::Select: use(n->a), use(n->b, d), use(n->c, d); break;
                case VKind::Shr:
                case VKind::Sar: use(n->a, d + n->imm < all ? int(d + n->imm) : all); break;
                case VKind::ShrV:
                case VKind::SarV: use(n->a), use(n->b); break;
                case VKind::ShlV: use(n->a, d), use(n->b); break;
                case VKind::And:
                    if (!n->mask && n->b->kind == VKind::Splat && n->b->lo == n->b->hi && n->b->lo >= 0)
                        d = min(d, max(1, 64 - std::countl_zero(u64(n->b->lo))));
                    use(n->a, n->mask ? 64 : d), use(n->b, n->mask ? 64 : d);
                    break;
                case VKind::Low: use(n->a, min(d, 8 * width_for(n->lo, n->hi))); break;
                default: use(n->a, n->a->mask ? 64 : d), n->b ? use(n->b, n->b->mask ? 64 : d) : void(); break;
            }
        }
        for (const auto& p : nodes_) {
            VNode* n = p.get();
            if (!n->users) continue;
            int by_range = width_for(n->lo, n->hi), narrow = min(by_range, round_width(n->demand));
            switch (n->kind) {
                case VKind::Splat:
                case VKind::Ramp:
                case VKind::Given:
                case VKind::Table: break;
                case VKind::Load: n->width = int(ty_size(n->scalar->mem)); break;
                case VKind::Cmp:
                case VKind::Min:
                case VKind::Max:
                case VKind::AbsDiff: {
                    bool uns = n->kind == VKind::Cmp && n->cmp >= Op::Ult && (n->a->lo < 0 || n->b->lo < 0);
                    n->width = uns ? bits_of(n->a->ty) / 8 : width_for(min(n->a->lo, n->b->lo), max(n->a->hi, n->b->hi));
                    if (n->kind == VKind::AbsDiff && n->width == 8) return false;
                    break;
                }
                case VKind::Average: n->width = width_for(min(n->a->lo, n->b->lo), max(n->a->hi, n->b->hi)); break;
                case VKind::Abs: n->width = signed_width(n->a); break;
                case VKind::Select: n->width = narrow; break;
                case VKind::Shr:
                case VKind::Sar: {
                    int by_value = n->kind == VKind::Shr && n->a->lo < 0 ? bits_of(n->ty) / 8 : width_for(n->a->lo, n->a->hi);
                    int need = n->demand + int(n->imm);
                    n->width = need < bits_of(n->ty) ? min(by_value, round_width(need)) : by_value;
                    break;
                }
                case VKind::ShlV:
                case VKind::ShrV:
                case VKind::SarV: n->width = bits_of(n->ty) / 8; break;
                case VKind::Mul:
                    n->width = narrow;
                    if (bool uns; narrow == 8 && !halves(n, &uns)) return false;
                    break;
                case VKind::Neg:
                case VKind::Not:
                case VKind::And:
                case VKind::Or:
                case VKind::Xor:
                    if (n->mask) {
                        n->width = max(n->a->width, n->b ? n->b->width : 0);
                        break;
                    }
                    [[fallthrough]];
                default: n->width = narrow; break;
            }
        }
        return true;
    }
    static int signed_width(const VNode* n) {
        for (int w = 1; w < 8; w *= 2)
            if (fits_signed(n->lo, n->hi, w)) return w;
        return 8;
    }
    template <class F> void each_ramp(F fn) {
        for (const auto& n : nodes_)
            if (n->kind == VKind::Ramp && n->users) fn(n.get());
    }
    // The scalars that the loop itself computes.
    template <class F> void each_scalar(F fn) {
        for (const auto& n : nodes_)
            if (n->users && (n->kind == VKind::Ramp || (n->kind == VKind::Splat && n->here))) fn(n.get());
    }
    int registers(int w) const { return max(1, lanes_ * w / 16); }
    // How many instructions the nodes take, about.
    int cost() const {
        int sum = 0;
        for (const auto& p : nodes_) {
            const VNode* n = p.get();
            if (!n->users || !n->width) continue;
            bool uns = false;
            if (n->kind == VKind::Mul && halves(n, &uns)) { // one instruction, that also widens
                sum += registers(n->width);
                continue;
            }
            if (!multiplied(n)) sum += registers(n->width) * (n->kind == VKind::Mul ? 2 : 1);
            for (const VNode* o : {n->a, n->b, n->c})
                if (o && o->width && o->width != n->width) sum += registers(max(o->width, n->width));
        }
        return sum;
    }

    // Code. The scalars of splats must be computed before `pre` ends; without a `pre`, all code goes to one place.
    IRBuilder ib() const { return IRBuilder(f_).collect(at_, *seq_); }
    void begin(Block* at, Vec<Inst*>* seq, Block* pre) { at_ = at, seq_ = seq, pre_ = pre; }
    IRBuilder outer(bool here = false) const { return pre_ && !here ? IRBuilder(f_).before_terminator(pre_) : ib(); }
    Inst* vop(const IRBuilder& b, ArmForm form, u32 insn, InitList<Inst*> ops) {
        IRBuilder c = b;
        Inst* i = c.make(Op::VOp, Ty::V128, ops);
        i->imm = arm_imm(form, insn);
        return i;
    }
    Inst* vop(u32 insn, Inst* a) { return vop(ib(), ArmForm::Unary, insn, {a}); }
    Inst* vop(u32 insn, Inst* a, Inst* b) { return vop(ib(), ArmForm::Binary, insn, {a, b}); }
    Inst* tied(u32 insn, Inst* d, Inst* a) { return vop(ib(), ArmForm::Tied, insn, {d, a}); }
    Inst* tied(u32 insn, Inst* d, Inst* a, Inst* b) { return vop(ib(), ArmForm::Tied, insn, {d, a, b}); }
    static u32 sized(u32 insn, int w) { return insn | u32(log2_of(w)) << 22; }

    Inst* constants(const Vec<i64>& v, usize from, int w) {
        u8 bytes[16];
        for (int k = 0; k < 16 / w; ++k) {
            i64 x = from + usize(k) < v.size() ? v[from + usize(k)] : 0;
            std::memcpy(bytes + k * w, &x, usize(w));
        }
        f_.local_consts.emplace_back(bytes, bytes + 16);
        Inst* c = outer().make(Op::VConst, Ty::V128, {});
        c->imm = -i64(f_.local_consts.size());
        c->mem = int_ty_of_width(w);
        return c;
    }
    // The node in lanes of w bytes.
    const Vec<Inst*>& get(VNode* n, int w) {
        Vec<Inst*>& out = n->parts[log2_of(w)];
        if (!out.empty()) return out;
        int regs = registers(w);
        if (!n->width) {
            if (n->kind == VKind::Splat) {
                auto pb = outer(n->here);
                Inst* x = n->scalar->is_const() ? pb.entry_const(n->ty, n->scalar->imm) : n->scalar;
                Inst* s = vop(pb, ArmForm::FromGpr, Neon::dup[log2_of(w)], {x});
                out.assign(usize(regs), s);
            } else {
                Vec<i64> steps = n->table;
                if (n->kind == VKind::Ramp)
                    for (int k = 0; k < max(lanes_, 16 / w); ++k) steps.push_back(i64(u64(n->imm) * u64(k)));
                Vec<Inst*> made;
                Inst* s = n->kind == VKind::Ramp ? vop(ib(), ArmForm::FromGpr, Neon::dup[log2_of(w)], {n->scalar}) : nullptr;
                for (int r = 0; r < regs; ++r) {
                    Inst* c = constants(steps, usize(r * 16 / w), w);
                    made.push_back(s ? vop(sized(Neon::add, w), s, c) : c);
                }
                n->parts[log2_of(w)] = made;
            }
            return n->parts[log2_of(w)];
        }
        if (w == n->width) {
            Vec<Inst*> made = compute(n, regs);
            return n->parts[log2_of(w)] = std::move(made);
        }
        Vec<Inst*> made;
        if (w > n->width) {
            const Vec<Inst*>& x = get(n, w / 2);
            u32 insn = (n->lo < 0 ? Neon::sxtl : Neon::uxtl) | u32(w / 2 * 8) << 16;
            for (Inst* p : x) {
                made.push_back(vop(insn, p));
                if (int(made.size()) < regs) made.push_back(vop(insn | Neon::high, p));
            }
        } else {
            u32 insn = 0;
            VNode* wide = w * 2 == n->width ? clipped_by_narrowing(n, w, &insn) : nullptr;
            const Vec<Inst*>& x = get(wide ? wide : n, w * 2);
            if (wide) {
                insn = sized(insn, w);
                for (usize k = 0; k < x.size(); k += 2) {
                    made.push_back(vop(insn, x[k]));
                    if (k + 1 < x.size()) made.back() = tied(insn | Neon::high, made.back(), x[k + 1]);
                }
            } else if (x.size() == 1) made.push_back(vop(sized(Neon::xtn, w), x[0]));
            else for (usize k = 0; k < x.size(); k += 2) made.push_back(vop(sized(Neon::uzp1, w), x[k], x[k + 1]));
        }
        return n->parts[log2_of(w)] = std::move(made);
    }

    // A sum's addend n, added to the registers acc of w-byte lanes. Only the total of all lanes counts, unless in_place.
    void accumulate(Vec<Inst*>& acc, VNode* n, int w, bool minus, bool in_place = false) {
        int nw = n->width;
        bool sign = n->lo < 0;
        if (!minus && n->kind == VKind::Mul && nw == w && w > 2 && n->users == 1 && lanes_ * w / 2 >= 8) {
            if (bool uns; halves(n, &uns)) {
                const Vec<Inst*>&x = get(n->a, w / 2), &y = get(n->b, w / 2);
                u32 insn = sized(uns ? Neon::umlal : Neon::smlal, w / 2);
                for (usize k = 0; k < x.size(); ++k) {
                    acc[2 * k] = tied(insn, acc[2 * k], x[k], y[k]);
                    if (2 * k + 1 < acc.size()) acc[2 * k + 1] = tied(insn | Neon::high, acc[2 * k + 1], x[k], y[k]);
                }
                return;
            }
        }
        if (in_place && nw && nw < w) {
            const Vec<Inst*>& x = get(n, w / 2);
            const u32 insn = sized(minus ? (sign ? Neon::ssubw : Neon::usubw) : sign ? Neon::saddw : Neon::uaddw, w / 2);
            for (usize k = 0; k < acc.size(); ++k) acc[k] = vop(k % 2 ? insn | Neon::high : insn, acc[k], x[k / 2]);
            return;
        }
        if (!minus && !in_place && nw && nw * 2 < w && lanes_ * nw == 8) nw *= 2;
        if (!minus && !in_place && nw && nw < w && lanes_ * nw >= 16) {
            Vec<Inst*> x = get(n, nw);
            for (; nw * 2 < w; nw *= 2)
                for (Inst*& p : x) p = vop(sized(sign ? Neon::saddlp : Neon::uaddlp, nw), p);
            for (usize k = 0; k < x.size(); ++k) acc[k] = tied(sized(sign ? Neon::sadalp : Neon::uadalp, nw), acc[k], x[k]);
            return;
        }
        const Vec<Inst*>& x = get(n, w);
        for (usize k = 0; k < x.size(); ++k) acc[k] = vop(sized(minus ? Neon::sub : Neon::add, w), acc[k], x[k]);
    }
    Inst* to_scalar(const IRBuilder& b, Inst* v, int w, u32 insn = 0) {
        IRBuilder c = b;
        Inst* r = c.make(Op::VToInt, w == 8 ? Ty::I64 : Ty::I32, {v});
        r->imm = arm_imm(ArmForm::ToGpr, insn ? insn : w == 8 ? Neon::umov_d0 : Neon::umov_s0);
        return r;
    }

   private:
    Function& f_;
    int lanes_;
    Vec<Unique<VNode>> nodes_;
    Block* at_ = nullptr;
    Block* pre_ = nullptr;
    Vec<Inst*>* seq_ = nullptr;

    Inst* zero(Ty t) { return IRBuilder(f_).at_index(f_.blocks[0], 0).constant(t, 0); }
    static VNode* ranged(VNode* n, i64 lo, i64 hi, bool exact = true) {
        Interval all = all_of(n->ty);
        if (!exact || lo < all.lo || hi > all.hi) lo = all.lo, hi = all.hi;
        n->lo = lo, n->hi = hi;
        return n;
    }
    VNode* shift(Op op, Ty ty, VNode* a, VNode* b) {
        int bits = bits_of(ty);
        if (b->kind != VKind::Splat) return nullptr;
        if (!b->scalar->is_const()) {
            VNode* n = node(op == Op::Shl ? VKind::ShlV : op == Op::Shr ? VKind::ShrV : VKind::SarV, ty, a, b);
            return ranged(n, 0, 0, false);
        }
        i64 s = b->scalar->imm & (bits - 1);
        if (!s) return a;
        if (op == Op::Shl) {
            VNode* n = node(VKind::Shl, ty, a);
            n->imm = s;
            i64 lo = 0, hi = 0;
            bool exact = !__builtin_mul_overflow(a->lo, s < 63 ? i64{1} << s : INT64_MAX, &lo)
                && !__builtin_mul_overflow(a->hi, s < 63 ? i64{1} << s : INT64_MAX, &hi);
            return ranged(n, lo, hi, exact);
        }
        // (x + y + 1) >> 1 and (x + y) >> 1 have an instruction that needs no wider lanes.
        if (s == 1 && a->kind == VKind::Add && a->lo >= 0) {
            VNode *x = a->a, *y = a->b, *one = nullptr;
            if (is_const(y, 1) && x->kind == VKind::Add) one = y, y = x->b, x = x->a;
            else if (is_const(x, 1) && y->kind == VKind::Add) one = x, x = y->a, y = y->b;
            else if (x->kind == VKind::Add && is_const(x->b, 1)) one = x->b, x = x->a;
            else if (y->kind == VKind::Add && is_const(y->b, 1)) one = y->b, y = y->a;
            if (x->lo >= 0 && y->lo >= 0 && max(x->hi, y->hi) <= 65535) {
                VNode* n = node(VKind::Average, ty, x, y);
                n->round = one != nullptr;
                return ranged(n, a->lo >> 1, a->hi >> 1);
            }
        }
        VNode* n = node(op == Op::Shr ? VKind::Shr : VKind::Sar, ty, a);
        n->imm = s;
        if (op == Op::Sar || a->lo >= 0) return ranged(n, a->lo >> s, a->hi >> s);
        return ranged(n, 0, i64((bits == 64 ? ~u64{0} : 0xFFFFFFFFull) >> s));
    }
    // The product that a sum or difference takes in with one instruction. Null: none.
    VNode* multiplied(const VNode* n) const {
        if (n->kind != VKind::Add && n->kind != VKind::Sub) return nullptr;
        for (VNode* m : {n->b, n->a}) {
            bool uns = false;
            if (m->kind == VKind::Mul && m->users == 1 && m->width == n->width && halves(m, &uns)) return m;
            if (n->kind == VKind::Sub) break;
        }
        return nullptr;
    }
    // If n is a value clipped to the range of lanes of w bytes, half as wide as its own: that value, and what clips as it narrows.
    static VNode* clipped_by_narrowing(const VNode* n, int w, u32* insn) {
        i64 lo = INT64_MIN, hi = INT64_MAX;
        const VNode* x = n;
        for (int k = 0; k < 2 && (x->kind == VKind::Min || x->kind == VKind::Max); ++k) {
            const bool second = x->b->kind == VKind::Splat && x->b->scalar->is_const();
            const VNode* bound = second ? x->b : x->a;
            if (bound->kind != VKind::Splat || !bound->scalar->is_const()) break;
            i64& to = x->kind == VKind::Min ? hi : lo;
            if (to != (x->kind == VKind::Min ? INT64_MAX : INT64_MIN)) break;
            to = bound->lo;
            x = second ? x->a : x->b;
        }
        if (x == n || lo > hi) return nullptr;
        const i64 top = i64{1} << (8 * w - 1);
        if (fits_signed(x->lo, x->hi, 2 * w)) {
            if (lo == -top && hi == top - 1) return *insn = Neon::sqxtn, const_cast<VNode*>(x);
            if (lo == 0 && hi == 2 * top - 1) return *insn = Neon::sqxtun, const_cast<VNode*>(x);
        }
        if (x->lo >= 0 && fits_unsigned(x->lo, x->hi, 2 * w) && lo <= 0 && hi == 2 * top - 1)
            return *insn = Neon::uqxtn, const_cast<VNode*>(x);
        return nullptr;
    }
    // Whether both operands come in lanes of half the width, so that one instruction widens and computes.
    bool halves(const VNode* n, bool* uns) const {
        int h = n->width / 2;
        if (!h) return false;
        i64 lo = min(n->a->lo, n->b->lo), hi = max(n->a->hi, n->b->hi);
        auto half = [&](const VNode* o) { return o->width ? o->width <= h : o->kind == VKind::Splat; };
        if (!half(n->a) || !half(n->b) || (!n->a->width && !n->b->width)) return false;
        *uns = fits_unsigned(lo, hi, h);
        return *uns || fits_signed(lo, hi, h);
    }

    Vec<Inst*> compute(VNode* n, int regs) {
        int w = n->width;
        Vec<Inst*> r;
        auto each2 = [&](u32 insn) {
            const Vec<Inst*>&x = get(n->a, w), &y = get(n->b, w);
            for (int k = 0; k < regs; ++k) r.push_back(vop(insn, x[usize(k)], y[usize(k)]));
        };
        auto each1 = [&](u32 insn) {
            for (Inst* x : get(n->a, w)) r.push_back(vop(insn, x));
        };
        auto widening = [&](u32 with_sign, u32 without) {
            bool uns = false;
            if (!halves(n, &uns)) return false;
            const Vec<Inst*>&x = get(n->a, w / 2), &y = get(n->b, w / 2);
            u32 insn = sized(uns ? without : with_sign, w / 2);
            for (usize k = 0; k < x.size(); ++k) {
                r.push_back(vop(insn, x[k], y[k]));
                if (int(r.size()) < regs) r.push_back(vop(insn | Neon::high, x[k], y[k]));
            }
            return true;
        };
        if (VNode* m = multiplied(n)) {
            bool uns = false;
            halves(m, &uns);
            const Vec<Inst*>&to = get(m == n->b ? n->a : n->b, w), &x = get(m->a, w / 2), &y = get(m->b, w / 2);
            const u32 insn = sized(n->kind == VKind::Sub ? (uns ? Neon::umlsl : Neon::smlsl) : uns ? Neon::umlal : Neon::smlal, w / 2);
            for (usize k = 0; k < usize(regs); ++k) r.push_back(tied(k % 2 ? insn | Neon::high : insn, to[k], x[k / 2], y[k / 2]));
            return r;
        }
        switch (n->kind) {
            case VKind::Load: fatal("internal: a vector load that nobody emitted");
            case VKind::Add: widening(Neon::saddl, Neon::uaddl) ? void() : each2(sized(Neon::add, w)); break;
            case VKind::Sub: widening(Neon::ssubl, Neon::usubl) ? void() : each2(sized(Neon::sub, w)); break;
            case VKind::Mul: widening(Neon::smull, Neon::umull) ? void() : each2(sized(Neon::mul, w)); break;
            case VKind::And: each2(Neon::and_); break;
            case VKind::Or: each2(Neon::orr); break;
            case VKind::Xor: each2(Neon::eor); break;
            case VKind::Not: each1(Neon::not_); break;
            case VKind::Neg: each1(sized(Neon::neg, w)); break;
            case VKind::Abs: each1(sized(Neon::abs, w)); break;
            case VKind::Low: r = get(n->a, w); break;
            case VKind::Average: each2(sized(n->round ? Neon::urhadd : Neon::uhadd, w)); break;
            case VKind::AbsDiff:
                each2(sized(fits_unsigned(min(n->a->lo, n->b->lo), max(n->a->hi, n->b->hi), w) ? Neon::uabd : Neon::sabd, w));
                break;
            case VKind::Shl:
                if (n->imm >= 8 * w) r.assign(usize(regs), constants({}, 0, w));
                else each1(Neon::shl_n | u32(8 * w + n->imm) << 16);
                break;
            case VKind::Shr:
            case VKind::Sar:
                // In lanes that hold a non-negative value without a sign bit, both kinds shift in zeros.
                each1((n->kind == VKind::Shr || !fits_signed(n->a->lo, n->a->hi, w) ? Neon::ushr_n : Neon::sshr_n)
                      | u32(16 * w - min(n->imm, i64(8 * w))) << 16);
                break;
            case VKind::ShlV:
            case VKind::ShrV:
            case VKind::SarV: {
                auto pb = outer(n->b->here);
                Inst* s = pb.make(Op::And, n->b->ty, {n->b->scalar, pb.entry_const(n->b->ty, 8 * w - 1)});
                if (n->kind != VKind::ShlV) s = pb.make(Op::Neg, n->b->ty, {s});
                s = vop(pb, ArmForm::FromGpr, Neon::dup[0], {s});
                u32 insn = sized(n->kind == VKind::SarV ? Neon::sshl : Neon::ushl, w);
                for (Inst* x : get(n->a, w)) r.push_back(vop(insn, x, s));
                break;
            }
            case VKind::Cmp: {
                Op op = n->cmp;
                bool uns = fits_unsigned(min(n->a->lo, n->b->lo), max(n->a->hi, n->b->hi), w) || op >= Op::Ult;
                const Vec<Inst*>&x = get(n->a, w), &y = get(n->b, w);
                bool swap = op == Op::Slt || op == Op::Sle || op == Op::Ult || op == Op::Ule;
                bool strict = op == Op::Slt || op == Op::Sgt || op == Op::Ult || op == Op::Ugt;
                u32 insn = op == Op::Eq || op == Op::Ne ? Neon::cmeq
                    : strict                            ? (uns ? Neon::cmhi : Neon::cmgt)
                                                        : (uns ? Neon::cmhs : Neon::cmge);
                for (usize k = 0; k < usize(regs); ++k) {
                    Inst* m = vop(sized(insn, w), swap ? y[k] : x[k], swap ? x[k] : y[k]);
                    r.push_back(op == Op::Ne ? vop(Neon::not_, m) : m);
                }
                break;
            }
            case VKind::Select: {
                const Vec<Inst*>&c = get(n->a, w), &t = get(n->b, w), &e = get(n->c, w);
                for (usize k = 0; k < usize(regs); ++k)
                    r.push_back(is_const(n->c, 0) ? vop(Neon::and_, c[k], t[k]) : tied(Neon::bsl, c[k], t[k], e[k]));
                break;
            }
            case VKind::Min:
            case VKind::Max: {
                bool uns = !fits_signed(min(n->a->lo, n->b->lo), max(n->a->hi, n->b->hi), w), up = n->kind == VKind::Max;
                if (w < 8) {
                    each2(sized(up ? (uns ? Neon::umax : Neon::smax) : (uns ? Neon::umin : Neon::smin), w));
                    break;
                }
                const Vec<Inst*>&x = get(n->a, w), &y = get(n->b, w);
                for (usize k = 0; k < usize(regs); ++k)
                    r.push_back(tied(Neon::bsl, vop(sized(Neon::cmgt, w), x[k], y[k]), up ? x[k] : y[k], up ? y[k] : x[k]));
                break;
            }
            default: fatal("internal: no code for a vector node");
        }
        return r;
    }
};

// Whether the arms of a select are the operands of its comparison: a minimum or maximum, or the absolute value of *x.
struct Extreme {
    enum Kind : u8 { None, Min, Max, Abs } kind = None;
    bool uns = false;
    Inst *x = nullptr, *y = nullptr;
};
Extreme extreme_of(const Inst* c, Inst* t, Inst* e) {
    if (!is_int_compare(c->op) || c->op == Op::Eq || c->op == Op::Ne) return {};
    Inst *a = c->ops[0], *b = c->ops[1];
    if (a->ty != t->ty) return {};
    bool less = c->op == Op::Slt || c->op == Op::Sle || c->op == Op::Ult || c->op == Op::Ule, uns = c->op >= Op::Ult;
    auto same = [](const Inst* p, const Inst* q) { return p == q || (p->is_const() && q->is_const(p->imm) && p->ty == q->ty); };
    if (same(a, t) && same(b, e)) return {less ? Extreme::Min : Extreme::Max, uns, a, b};
    if (same(a, e) && same(b, t)) return {less ? Extreme::Max : Extreme::Min, uns, a, b};
    auto negates = [&](const Inst* n) {
        return (n->op == Op::Neg && n->ops[0] == a) || (n->op == Op::Sub && n->ops[0]->is_const(0) && n->ops[1] == a);
    };
    if (uns || !b->is_const() || b->imm < -1 || b->imm > (c->op == Op::Slt || c->op == Op::Sge ? 1 : 0)) return {};
    if (b->imm == -1 && c->op != Op::Sgt && c->op != Op::Sle) return {};
    if (less ? e == a && negates(t) : t == a && negates(e)) return {Extreme::Abs, false, a, nullptr};
    return {};
}

// Clips to n bits that are written with a mask: (x + 0x80) & ~0xFF ? (x >> 31) ^ 0x7F : x, and x & ~0xFF ? ~x >> 31 : x.
struct Clip {
    Inst* x = nullptr;
    i64 lo = 0, hi = 0;
};
Clip clip_of(const Inst* c, Inst* t, Inst* e, int bits_read) {
    if ((c->op == Op::Ne || c->op == Op::Eq) && c->ops[1]->is_const(0)) {
        if (c->op == Op::Eq) swap(t, e);
        c = c->ops[0];
    }
    if (c->op != Op::And || !c->ops[1]->is_const() || c->ops[1]->imm >= -1) return {};
    Inst* x = c->ops[0];
    const int all = bits_of(x->ty), n = std::countr_zero(u64(c->ops[1]->imm));
    if (n >= all || const_imm(x->ty, c->ops[1]->imm) != -(i64{1} << n) || t->ty != x->ty || e->ty != x->ty) return {};
    const bool sign = n > 1 && x->op == Op::Add && x->ops[1]->is_const(const_imm(x->ty, i64{1} << (n - 1)));
    if (sign) x = x->ops[0];
    bool whole = bits_read <= n || sign; // whether the other arm gives the bound itself, not only its low bits
    auto inner = [&](Inst* a) { // without extensions that keep what is in the range
        for (;;) {
            const bool sx = a->op == Op::SExt8 || a->op == Op::SExt16;
            const int to = sx ? (a->op == Op::SExt8 ? 8 : 16) : a->op == Op::ZExt8 ? 8 : a->op == Op::ZExt16 ? 16 : 0;
            if (!to || (sign ? !sx || to < n : sx ? to <= n : to < n)) return a;
            whole |= !sign && to == n && !sx;
            a = a->ops[0];
        }
    };
    e = inner(e);
    if (e != x) return {};
    if (bits_read > n) whole = sign;
    t = inner(t);
    if (sign) {
        const i64 top = (i64{1} << (n - 1)) - 1;
        const Inst* s = t->ops[0];
        if (t->op != Op::Xor || !t->ops[1]->is_const(top) || s->op != Op::Sar || s->ops[0] != x || !s->ops[1]->is_const(all - 1)) return {};
        return {x, -top - 1, top};
    }
    const i64 top = i64(~u64{0} >> (64 - n));
    if (t->op == Op::And && t->ops[1]->is_const(top)) t = t->ops[0], whole = true;
    const bool first = t->op == Op::Sar && t->ops[1]->is_const(all - 1) && t->ops[0]->op == Op::Not && t->ops[0]->ops[0] == x;
    const bool last = t->op == Op::Not && t->ops[0]->op == Op::Sar && t->ops[0]->ops[1]->is_const(all - 1) && t->ops[0]->ops[0] == x;
    return whole && (first || last) ? Clip{x, 0, top} : Clip{};
}
template <class ValueOf>
VNode* clip(NeonGraph& g, Ty ty, const Clip& k, ValueOf value) {
    VNode* a = value(k.x);
    return a ? g.bounded(ty, a, k.lo, k.hi) : nullptr;
}
// The node of a clip of which only the low bits are stored. Null: x is none.
template <class ValueOf>
VNode* clipped(NeonGraph& g, Inst* x, int bits_read, ValueOf value) {
    if (x->op != Op::Select) return nullptr;
    Clip k = clip_of(x->ops[0], x->ops[1], x->ops[2], bits_read);
    return k.x ? clip(g, x->ty, k, value) : nullptr;
}

// c ? t : e
template <class ValueOf>
VNode* choice(NeonGraph& g, Ty ty, Inst* c, Inst* t, Inst* e, ValueOf value) {
    if (Extreme x = extreme_of(c, t, e); x.kind != Extreme::None) {
        VNode *a = value(x.x), *b = a && x.y ? value(x.y) : nullptr;
        if (!a || (x.y && !b)) return nullptr;
        VNode* n = x.kind == Extreme::Abs ? g.absolute(ty, a) : g.minmax(x.kind == Extreme::Max, x.uns, ty, a, b);
        if (n) return n;
    }
    if (Clip k = clip_of(c, t, e, 64); k.x)
        if (VNode* n = clip(g, ty, k, value)) return n;
    VNode *m = value(c), *a = m ? value(t) : nullptr, *b = a ? value(e) : nullptr;
    return b ? g.select(ty, m, a, b) : nullptr;
}

// What an instruction whose operands are nodes computes. Null: nothing that has a node.
template <class ValueOf>
VNode* node_for(NeonGraph& g, const Inst* i, ValueOf value) {
    if (i->ty != Ty::I32 && i->ty != Ty::I64) return nullptr;
    auto unary = [&](auto&& make) -> VNode* {
        VNode* a = value(i->ops[0]);
        return a ? make(a) : nullptr;
    };
    if (is_int_compare(i->op)) {
        VNode *a = value(i->ops[0]), *b = a ? value(i->ops[1]) : nullptr;
        return b ? g.compare(i->op, a, b) : nullptr;
    }
    switch (i->op) {
        case Op::Add:
        case Op::Sub:
        case Op::Mul:
        case Op::And:
        case Op::Or:
        case Op::Xor:
        case Op::Shl:
        case Op::Shr:
        case Op::Sar: {
            VNode *a = value(i->ops[0]), *b = a ? value(i->ops[1]) : nullptr;
            return b ? g.binary(i->op, i->ty, a, b) : nullptr;
        }
        case Op::Neg: return unary([&](VNode* a) { return g.negated(i->ty, a); });
        case Op::Not: return unary([&](VNode* a) { return g.inverted(i->ty, a); });
        case Op::SExt8: return unary([&](VNode* a) { return g.low(i->ty, a, 8, true); });
        case Op::ZExt8: return unary([&](VNode* a) { return g.low(i->ty, a, 8, false); });
        case Op::SExt16: return unary([&](VNode* a) { return g.low(i->ty, a, 16, true); });
        case Op::ZExt16: return unary([&](VNode* a) { return g.low(i->ty, a, 16, false); });
        case Op::SExt:
        case Op::Trunc: return unary([&](VNode* a) { return g.low(i->ty, a, 32, true); });
        case Op::ZExt: return unary([&](VNode* a) { return g.low(i->ty, a, 32, false); });
        case Op::Select: return choice(g, i->ty, i->ops[0], i->ops[1], i->ops[2], value);
        default: return nullptr;
    }
}

class NeonLoops {
   public:
    explicit NeonLoops(Function& f) : f_(f) {}
    bool run() {
        bool changed = false;
        for (usize k = 0, n = f_.blocks.size(); k < n; ++k)
            if (match(f_.blocks[k])) transform(), changed = true;
        return changed;
    }
    bool matches(Block* b) { return match(b); }
    bool same_address(const Inst* a, const Inst* b) const {
        Sum p, q;
        add_terms(a, 1, &p), add_terms(b, 1, &q);
        return p == q && p.c == q.c;
    }

   private:
    Function& f_;
    Block *b_ = nullptr, *pre_ = nullptr, *exit_ = nullptr;
    Vec<Block*> blocks_;  // of the loop, each after its predecessors
    Vec<u8> always_;      // whether every iteration comes through the block
    Vec<Block*> exiting_; // the last, and perhaps one before it: then what follows that has no effects
    usize pre_idx_ = 0, back_idx_ = 0;

    struct Counter {
        Inst *phi, *next;
        i64 step;
        u8 tested = 0; // 1: the next value is below something, as a signed number; 2: unsigned
    };
    struct Result { // a value that each iteration combines with new terms
        Inst *phi, *last;
        Op op;
        bool is_max = false, uns = false;
        Vec<Pair<VNode*, bool>> terms;
        Vec<Inst*> acc;
    };
    struct Test { // the loop goes on while left - right (or right - left) is at least `least` in its next iteration
        Inst *left, *right;
        bool exact;
        i64 slack;
        bool uns = false;
        i64 step = 0; // not 0: what is tested moves by this much, a power of two; an address if it is unsigned and 64 bits wide
        bool wraps = false; // it may pass the end of its type in the last step
    };
    struct Access {
        Inst* i;
        VNode* node;
        VNode* value;
        int part = 0; // of a store: which one of the unroll_ neighbors it is
        int group = -1;
    };
    struct Step {
        i64 c = 0;
        Inst* by = nullptr; // times this, if not null
    };
    struct Wrap { // a 32-bit value that is used as a wider number, so it must not wrap around
        Inst* x;
        bool sign;
        Step step;
    };
    struct Stride {
        Inst* by;
        i64 must_be;
    };
    Vec<Counter> counters_;
    Vec<Result> results_;
    Vec<Test> tests_;
    Vec<Access> accesses_;
    Vec<Stride> strides_;
    mutable Vec<Wrap> wraps_;
    Vec<Pair<Inst*, Inst*>> fixed_; // a load from the same address in every iteration, and its copy before the loop
    Vec<Pair<Inst*, Inst*>> live_out_; // a value used after the loop; filled in with what the vector loop leaves
    Optional<NeonGraph> g_;
    Vec<Pair<const Inst*, VNode*>> values_;
    Vec<Inst*> links_; // instructions of results_
    int lanes_ = 0;
    i64 rest_ = 0; // at most so many lanes are left after the vector loop
    int unroll_ = 1; // so many lanes are one iteration, see match_unrolled
    i64 iterations(i64 lanes) const { return lanes / unroll_; }

    bool inside(const Inst* i) const { return contains(blocks_, i->block); }

    const Counter* counter_of(const Inst* phi) const {
        for (const Counter& c : counters_)
            if (c.phi == phi) return &c;
        return nullptr;
    }
    // By how much a value grows with each iteration.
    bool step_of(const Inst* x, Step* s, int depth = 0) const {
        *s = {};
        if (!inside(x) || x->is_const()) return true;
        if (depth > 12) return false;
        if (x->op == Op::Phi) {
            const Counter* c = counter_of(x);
            if (c) s->c = c->step;
            return c != nullptr;
        }
        Step p, q;
        switch (x->op) {
            case Op::Add:
            case Op::Sub:
                if (!step_of(x->ops[0], &p, depth + 1) || !step_of(x->ops[1], &q, depth + 1)) return false;
                if (p.by && (q.by || q.c)) return false;
                if (q.by && (p.c || x->op == Op::Sub)) return false;
                if (p.by || q.by) return *s = p.by ? p : q, true;
                return x->op == Op::Add ? !__builtin_add_overflow(p.c, q.c, &s->c) : !__builtin_sub_overflow(p.c, q.c, &s->c);
            case Op::Shl:
            case Op::Mul: {
                usize l = 0;
                if (!step_of(x->ops[0], &p, depth + 1) || !step_of(x->ops[1], &q, depth + 1)) return false;
                if (!p.c && !q.c) return true;
                if (x->op == Op::Mul && !p.c) swap(p, q), l = 1;
                if (q.c || q.by) return false;
                Inst* times = x->ops[1 - l];
                if (times->is_const()) {
                    i64 k = x->op == Op::Mul ? times->imm : i64{1} << (times->imm & 31);
                    s->by = p.by;
                    return !__builtin_mul_overflow(p.c, k, &s->c);
                }
                if (x->op != Op::Mul || p.by || inside(times)) return false;
                *s = {p.c, times};
                return true;
            }
            case Op::Trunc: return step_of(x->ops[0], s, depth + 1) && !s->by;
            case Op::ZExt:
            case Op::SExt: { // the narrow value must not wrap around: known, or to be tested before the loop
                if (!step_of(x->ops[0], s, depth + 1)) return false;
                if (!s->c) return true;
                bool sign = x->op == Op::SExt;
                Inst* y = x->ops[0];
                if (y->op == Op::Phi && counter_of(y)->tested == (sign ? 1 : 2)) return true;
                auto fine = [&](const Inst* p) { return p->op == Op::Phi && counter_of(p) && counter_of(p)->next->nsw; };
                if (sign && (fine(y) || (y->op == Op::Add && y->nsw && fine(y->ops[0]) && y->ops[1]->is_const()))) return true;
                if (none_of(wraps_, [&](const Wrap& w) { return w.x == y && w.sign == sign; })) wraps_.push_back({y, sign, *s});
                return true;
            }
            default: return false;
        }
    }

    // A loop with the header b, one way in, and bodies of ifs at most.
    bool match_shape(Block* b) {
        b_ = b, blocks_.clear(), always_.clear(), exiting_.clear();
        if (b->vector_loop || b->preds.size() != 2) return false;
        if (any_of(b->preds, [](const Block* p) {  // the last iterations of a loop that is in vectors already
                return p->vector_loop || any_of(p->preds, [](const Block* q) { return q->vector_loop; });
            }))
            return false;
        Block* latch = nullptr;
        for (usize k = 0; k < 2 && !latch; ++k) {
            Vec<Block*> todo{b->preds[k]};
            blocks_ = {b};
            bool ok = true;
            while (!todo.empty() && ok) {
                Block* x = todo.back();
                todo.pop_back();
                if (contains(blocks_, x)) continue;
                blocks_.push_back(x);
                ok = blocks_.size() <= 16 && !x->preds.empty() && x != b->preds[1 - k];
                for (Block* p : x->preds) todo.push_back(p);
            }
            if (ok) latch = b->preds[k], back_idx_ = k, pre_idx_ = 1 - k;
        }
        if (!latch) return false;
        pre_ = b->preds[pre_idx_];
        if (std::ranges::count(pre_->succs, b) != 1) return false;
        // in order, and without another loop inside
        Vec<Block*> all = std::move(blocks_);
        blocks_ = {b};
        while (blocks_.size() < all.size()) {
            Block* next = nullptr;
            for (Block* x : all)
                if (!contains(blocks_, x) && x->preds.size() <= 4
                    && all_of_range(x->preds, [&](Block* p) { return contains(blocks_, p); })) {
                    next = x;
                    break;
                }
            if (!next) return false;
            blocks_.push_back(next);
        }
        if (blocks_.back() != latch) return false;
        exit_ = nullptr;
        for (Block* x : blocks_) {
            const Inst* t = x->terminator();
            if (!t || (t->op != Op::Br && t->op != Op::CondBr) || (x->succs.size() == 2 && x->succs[0] == x->succs[1])) return false;
            for (Block* y : x->succs) {
                if (contains(blocks_, y)) {
                    if (y == b && x != latch) return false;
                    continue;
                }
                if (exit_ && exit_ != y) return false;
                exit_ = y;
                exiting_.push_back(x);
            }
        }
        if (!exit_ || exiting_.back() != latch || latch->succs[0] != b) return false;
        // every iteration comes through a block if no edge leads past it
        for (usize k = 0; k < blocks_.size(); ++k) {
            bool past = false;
            for (usize p = 0; p < k; ++p)
                for (const Block* y : blocks_[p]->succs)
                    past |= y != b && y != exit_ && usize(find(blocks_, y) - blocks_.begin()) > k;
            always_.push_back(!past);
        }
        if (exiting_.size() == 1) return true;
        if (exiting_.size() != 2 || blocks_.size() < 2 || exiting_[0] != blocks_[blocks_.size() - 2] || latch->preds.size() != 1
            || exiting_[0]->succs[0] != latch || !always_[blocks_.size() - 2])
            return false;
        for (const Inst* i : latch->insts)
            if (!is_pure(i->op) && i->op != Op::CondBr) return false;
        usize k = pred_index(exit_, exiting_[0]), l = pred_index(exit_, latch);
        return all_of_range(exit_->phis(), [&](const Inst* p) { return p->ops[k] == p->ops[l]; });
    }
    template <class R, class F> static bool all_of_range(const R& r, F f) {
        for (const auto& x : r)
            if (!f(x)) return false;
        return true;
    }
    bool always(const Block* x) const { return always_[usize(find(blocks_, x) - blocks_.begin())]; }

    // A select, or a value that an if with or without an else leaves: c ? t : e.
    struct Choice {
        Inst *c = nullptr, *t = nullptr, *e = nullptr;
    };
    Choice choice_of(const Inst* x) const {
        if (x->op == Op::Select) return {x->ops[0], x->ops[1], x->ops[2]};
        const Block* j = x->block;
        if (x->op != Op::Phi || j == b_ || j->preds.size() != 2) return {};
        for (int k = 0; k < 2; ++k) {
            const Block *p = j->preds[usize(k)], *q = j->preds[usize(1 - k)];
            const Block* a = p->preds.size() == 1 && p != b_ && p->succs.size() == 1 ? p->preds[0] : nullptr;
            if (!a || a->succs.size() != 2) continue;
            bool other = q == a || (q != b_ && q->succs.size() == 1 && q->preds.size() == 1 && q->preds[0] == a);
            if (!other || !contains(blocks_, a)) continue;
            Inst *vp = x->ops[usize(k)], *vq = x->ops[usize(1 - k)], *c = a->terminator()->ops[0];
            return a->succs[0] == p ? Choice{c, vp, vq} : Choice{c, vq, vp};
        }
        return {};
    }
    // In which lanes control goes from the k-th predecessor to a block, or comes to a block. True: *all.
    VNode* edge_mask(Block* from, const Block* to, bool* all, int depth) {
        VNode* m = block_mask(from, all, depth + 1);
        if (!m && !*all) return nullptr;
        if (from->succs.size() == 1) return m;
        VNode* c = g_->mask_of(value(from->terminator()->ops[0]));
        if (!c) return *all = false, nullptr;
        if (from->succs[1] == to) c = g_->compare(Op::Eq, c, g_->zero_node());
        if (*all) return *all = false, c;
        return g_->binary(Op::And, Ty::I32, m, c);
    }
    VNode* block_mask(Block* x, bool* all, int depth) {
        *all = false;
        if (depth > 8) return nullptr;
        if (x == b_ || always(x)) return *all = true, nullptr;
        VNode* m = nullptr;
        for (Block* p : x->preds) {
            bool every = false;
            VNode* e = edge_mask(p, x, &every, depth);
            if (!e || every) return *all = every, nullptr;
            m = m ? g_->binary(Op::Or, Ty::I32, m, e) : e;
        }
        return m;
    }

    void note_tested(const Inst* next, u8 how) {
        for (Counter& c : counters_)
            if (c.next == next && c.step == 1) c.tested = how;
    }
    // p < end or p <= last, where p is the next address: a value that starts anywhere, and moves by a power of two.
    bool match_end(const Inst* c, i64 left, i64 right) {
        const bool swapped = !left, last = c->op == Op::Ule || c->op == Op::Uge;
        const i64 d = left + right;
        if (c->ops[0]->ty != Ty::I64 || (left && right) || d <= 0 || d > 64 || !std::has_single_bit(u64(d))) return false;
        if (c->op != (swapped ? (last ? Op::Uge : Op::Ugt) : (last ? Op::Ule : Op::Ult))) return false;
        Inst *l = c->ops[swapped], *r = c->ops[!swapped];
        tests_.push_back({r, l, false, last ? d : d - 1, true, d});
        return true;
    }
    // The same for numbers, in either direction: i < n after i += 2, or n > 0 after n -= 4.
    bool match_stride(const Inst* c, i64 left, i64 right) {
        const bool swapped = !left, last = c->op == Op::Sle || c->op == Op::Sge || c->op == Op::Ule || c->op == Op::Uge;
        const i64 step = left + right, d = step < 0 ? -step : step;
        if ((left && right) || d < 2 || d > 8 || !std::has_single_bit(u64(d))) return false;
        const Op op = swapped ? mirrored_compare(c->op) : c->op;
        const bool uns = op == Op::Ult || op == Op::Ule;
        if (step < 0 ? op != Op::Sgt && op != Op::Sge : op != Op::Slt && op != Op::Sle && !(uns && c->ops[0]->ty == Ty::I32)) return false;
        Inst *moves = c->ops[swapped], *end = c->ops[!swapped];
        tests_.push_back({step < 0 ? moves : end, step < 0 ? end : moves, false, last ? d : d - 1, uns, d, uns || !moves->nsw});
        return true;
    }
    bool match_test(const Inst* c, int depth = 0) {
        if (inside(c) && depth < 2 && c->op == Op::And && is_compare(c->ops[0]->op) && is_compare(c->ops[1]->op))
            return match_test(c->ops[0], depth + 1) && match_test(c->ops[1], depth + 1);
        if (inside(c) && depth < 2 && c->op == Op::Select && c->ops[2]->is_const(0) && is_compare(c->ops[1]->op))
            return match_test(c->ops[0], depth + 1) && match_test(c->ops[1], depth + 1);
        if (!inside(c) || !is_int_compare(c->op) || c->ops[0]->ty != c->ops[1]->ty) return false;
        Step p, q;
        if (!step_of(c->ops[0], &p) || !step_of(c->ops[1], &q) || p.by || q.by) return false;
        i64 d = p.c - q.c;
        if (match_end(c, p.c, q.c) || match_stride(c, p.c, q.c)) return true;
        if (d != 1 && d != -1) return false;
        Inst *l = c->ops[0], *r = c->ops[1];
        switch (c->op) {
            case Op::Slt:
            case Op::Sle:
                if (d != 1) return false;
                tests_.push_back({r, l, false, c->op == Op::Sle});
                if (c->op == Op::Slt) note_tested(l, 1);
                return true;
            case Op::Sgt:
            case Op::Sge:
                if (d != -1) return false;
                tests_.push_back({l, r, false, c->op == Op::Sge});
                return true;
            case Op::Ne: tests_.push_back({d == 1 ? r : l, d == 1 ? l : r, true, 0}); return true;
            case Op::Ult:
                if (d != 1 || l->ty != Ty::I32) return false;
                tests_.push_back({r, l, false, 0, true});
                note_tested(l, 2);
                return true;
            default: return false;
        }
    }

    // The node of a value that the loop's code uses.
    VNode* value(Inst* x) {
        for (auto& [i, n] : values_)
            if (i == x) return n;
        VNode* n = make(x);
        values_.push_back({x, n});
        return n;
    }
    VNode* make(Inst* x) {
        if (!is_int_ty(x->ty)) return nullptr;
        if (!inside(x) || x->is_const()) return g_->splat(x);
        if (contains(links_, x)) return nullptr;
        if (x->op == Op::Load) {
            for (Access& a : accesses_)
                if (a.i == x) return a.node;
            for (auto& [l, before] : fixed_)
                if (l == x) return g_->splat(before ? before : x);
            return nullptr;
        }
        if (Step s; step_of(x, &s)) {
            if (s.by || (s.c && unroll_ > 1)) return nullptr;
            VNode* n = g_->node(VKind::Ramp, x->ty);
            n->scalar = x, n->imm = s.c;
            Interval r = all_of(x->ty);
            n->lo = r.lo, n->hi = r.hi;
            return n;
        }
        auto of = [&](Inst* o) { return value(o); };
        if (x->op != Op::Phi) return node_for(*g_, x, of);
        if (x->block == b_) return nullptr;
        if (Choice h = choice_of(x); h.c) return choice(*g_, x->ty, h.c, h.t, h.e, of);
        usize last = x->ops.size() - 1;
        VNode* n = value(x->ops[last]);
        for (usize k = 0; k < last && n; ++k) {
            bool all = false;
            VNode *m = edge_mask(x->block->preds[k], x->block, &all, 0), *v = m ? value(x->ops[k]) : nullptr;
            n = v ? g_->select(x->ty, m, v, n) : nullptr;
        }
        return n;
    }

    usize uses_inside(const Inst* i) const {
        usize n = 0;
        for (const Block* x : blocks_) n += uses_in(x, i);
        return n;
    }
    bool reaches(const Inst* x, const Inst* phi, int depth = 0) const {
        if (x == phi) return true;
        if (!inside(x) || depth > 24) return false;
        if (Choice h = choice_of(x); h.c) return reaches(h.t, phi, depth + 1) || reaches(h.e, phi, depth + 1);
        if (x->op != Op::Add && x->op != Op::Sub && x->op != Op::And && x->op != Op::Or && x->op != Op::Xor) return false;
        return any_of(x->ops, [&](const Inst* o) { return reaches(o, phi, depth + 1); });
    }
    // phi = ((phi + x) + y) - z, some of it perhaps under an if: the links of the chain, and its terms.
    bool match_result(Inst* phi) {
        if (phi->ty != Ty::I32 && phi->ty != Ty::I64) return false;
        Inst* last = phi->ops[back_idx_];
        if (!inside(last) || last == phi) return false;
        Result r{phi, last, Op::Add, false, false, {}, {}};
        if (Choice h = choice_of(last); h.c) {
            Extreme x = extreme_of(h.c, h.t, h.e);
            if (x.kind == Extreme::Min || x.kind == Extreme::Max) {
                if (phi->ty != Ty::I32 || (x.x == phi) == (x.y == phi) || uses_inside(phi) != 2 || uses_inside(last) != 1
                    || uses_in(f_, h.c) != 1)
                    return false;
                r.op = Op::Select, r.is_max = x.kind == Extreme::Max, r.uns = x.uns;
                links_.push_back(last), links_.push_back(h.c);
                pending_.push_back({results_.size(), x.x == phi ? x.y : x.x, false, {}});
                results_.push_back(std::move(r));
                return true;
            }
        }
        auto links = [](const Inst* i) {
            return i->op == Op::Add || i->op == Op::Sub || i->op == Op::And || i->op == Op::Or || i->op == Op::Xor;
        };
        bool known = false;
        usize uses = 1;
        for (Inst* x = last; x != phi;) {
            if (!inside(x) || uses_inside(x) != uses || (x != last && uses_in(f_, x) != uses)) return false;
            uses = 1;
            links_.push_back(x);
            Choice h = choice_of(x);
            Inst* step = x; // rest op term
            if (h.c) {
                bool in_t = links(h.t) && inside(h.t) && contains(h.t->ops, h.e);
                step = in_t ? h.t : h.e;
                Inst* rest = in_t ? h.e : h.t;
                if (!links(step) || !inside(step) || !contains(step->ops, rest) || uses_in(f_, step) != 1) return false;
                (in_t ? h.e : h.t) = nullptr;
                links_.push_back(step);
                uses = 2;
            }
            if (!links(step)) return false;
            Op op = step->op == Op::Sub ? Op::Add : step->op;
            if (known && op != r.op) return false;
            r.op = op, known = true;
            bool first = h.c ? step->ops[0] == rest_of(x, step) : reaches(step->ops[0], phi);
            if (!first && (step->op == Op::Sub || (!h.c && !reaches(step->ops[1], phi)))) return false;
            pending_.push_back({results_.size(), step->ops[first ? 1 : 0], step->op == Op::Sub, h});
            x = step->ops[first ? 0 : 1];
        }
        if (uses_inside(phi) != uses) return false;
        results_.push_back(std::move(r));
        return true;
    }
    Inst* rest_of(const Inst* x, const Inst* step) const {
        Choice h = choice_of(x);
        return h.t == step ? h.e : h.t;
    }
    struct Pending {
        usize result;
        Inst* term;
        bool minus;
        Choice when; // only if c is true (t is set) or false (e is)
    };
    Vec<Pending> pending_;

    // Unrolled code: each iteration stores unroll_ neighbors, all computed in the same way from what lies as many elements
    // further on. Then every one of them is a lane, and the values of the first stand for all.
    bool match_unrolled() {
        if (blocks_.size() != 1 || !results_.empty() || !strides_.empty()) return false;
        int groups = 0;
        for (Access& a : accesses_) {
            if (a.i->op != Op::Store || a.group >= 0) continue;
            Sum p;
            add_terms(a.i->ops[0], 1, &p);
            const i64 size = i64(ty_size(a.i->mem));
            Vec<Access*> parts;
            Vec<i64> at;
            for (Access& o : accesses_) {
                Sum q;
                if (o.i->op == Op::Store && o.i->mem == a.i->mem) add_terms(o.i->ops[0], 1, &q);
                if (q.terms.empty() || !(p == q)) continue;
                if (o.i->tbaa != a.i->tbaa) return false;
                parts.push_back(&o), at.push_back(q.c);
            }
            if (int(parts.size()) != unroll_) return false;
            const i64 low = *std::ranges::min_element(at);
            Vec<Access*> sorted(parts.size(), nullptr);
            for (usize k = 0; k < parts.size(); ++k) {
                const i64 n = (at[k] - low) / size;
                if ((at[k] - low) % size || n >= unroll_ || sorted[usize(n)]) return false;
                sorted[usize(n)] = parts[k];
                parts[k]->part = int(n), parts[k]->group = groups;
            }
            ++groups;
            budget_ = 2000;
            for (int k = 1; k < unroll_; ++k) {
                same_.clear();
                if (!shifted(sorted[0]->i->ops[1], sorted[usize(k)]->i->ops[1], k)) return false;
            }
        }
        return groups > 0;
    }
    int budget_ = 0;
    Vec<Pair<const Inst*, const Inst*>> same_; // pairs known to be right
    // Whether y is computed as x is, from what lies k elements further on.
    bool shifted(const Inst* x, const Inst* y, int k, int depth = 0) {
        if (--budget_ < 0 || depth > 40 || x->ty != y->ty) return false;
        if (x->is_const() || y->is_const()) return x->is_const() && y->is_const() && const_imm(x->ty, x->imm) == const_imm(y->ty, y->imm);
        if (!inside(x) || !inside(y)) return x == y;
        if (contains(same_, Pair<const Inst*, const Inst*>{x, y})) return true;
        // an int that is loaded and then extended is one that is loaded as a long
        auto load_of = [](const Inst* i) {
            if ((i->op == Op::SExt || i->op == Op::ZExt) && i->ops[0]->op == Op::Load && i->ops[0]->mem == Ty::I32)
                return Pair<const Inst*, bool>{i->ops[0], i->op == Op::SExt};
            return Pair<const Inst*, bool>{i->op == Op::Load ? i : nullptr, i->mem_signed};
        };
        bool ok = false;
        const auto [l, l_sign] = load_of(x);
        const auto [m, m_sign] = load_of(y);
        if (l || m) {
            if (!l || !m || l->mem != m->mem || l->tbaa != m->tbaa || (l->mem != x->ty && l_sign != m_sign)) return false;
            const bool stays = is_fixed(l);
            if (stays != is_fixed(m)) return false;
            Sum p, q;
            add_terms(l->ops[0], 1, &p), add_terms(m->ops[0], 1, &q);
            ok = p == q && q.c - p.c == (stays ? 0 : k * i64(ty_size(l->mem)));
        } else if (x->op != y->op || x->op == Op::Phi || x->ops.size() != y->ops.size() || x->imm != y->imm) {
            return false;
        } else if (x->op == Op::Add) { // the terms in any order
            Vec<const Inst*> a, b;
            if (!terms_of(x, a) || !terms_of(y, b) || a.size() != b.size()) return false;
            ok = true;
            for (const Inst* t : a) {
                auto u = std::ranges::find_if(b, [&](const Inst* o) { return shifted(t, o, k, depth + 1); });
                if (u == b.end()) return false;
                b.erase(u);
            }
        } else {
            auto all = [&](usize flip) {
                for (usize o = 0; o < x->ops.size(); ++o)
                    if (!shifted(x->ops[o], y->ops[o ^ flip], k, depth + 1)) return false;
                return true;
            };
            const bool swaps = x->op == Op::Mul || x->op == Op::And || x->op == Op::Or || x->op == Op::Xor;
            ok = all(0) || (swaps && all(1));
        }
        if (ok) same_.push_back({x, y});
        return ok;
    }
    bool terms_of(const Inst* x, Vec<const Inst*>& out) const {
        if (x->op != Op::Add || !inside(x)) return out.push_back(x), out.size() <= 40;
        return terms_of(x->ops[0], out) && terms_of(x->ops[1], out);
    }
    bool is_fixed(const Inst* l) const {
        return any_of(fixed_, [&](const auto& p) { return p.first == l; });
    }

    bool match(Block* b) {
        if (!match_shape(b)) return false;
        usize size = 0;
        for (const Block* x : blocks_) size += x->insts.size();
        if (size > 200) return false;
        counters_.clear(), results_.clear(), tests_.clear(), accesses_.clear(), strides_.clear(), wraps_.clear(), live_out_.clear(), values_.clear();
        links_.clear(), pending_.clear(), fixed_.clear();
        unroll_ = 1;
        g_.reset();
        Vec<Inst*> others;
        for (Inst* p : b->phis()) {
            Inst* n = p->ops[back_idx_];
            if ((p->ty == Ty::I32 || p->ty == Ty::I64) && n->op == Op::Add && inside(n) && always(n->block) && n->ops[0] == p && n->ops[1]->is_const())
                counters_.push_back({p, n, n->ops[1]->imm});
            else others.push_back(p);
        }
        if (counters_.empty()) return false;
        for (const Block* x : exiting_)
            if (!match_test(x->terminator()->ops[0])) return false;
        for (Inst* p : others)
            if (!match_result(p)) return false;
        // what the loop reads and writes
        i64 narrowest = 8, widest = 1, stores = 0;
        for (Block* x : blocks_) {
            for (Inst* i : x->insts) {
                if (i->op != Op::Load && i->op != Op::Store) {
                    if (i->op != Op::Phi && i->op != Op::CondBr && i->op != Op::Br && !is_pure(i->op)) return false;
                    continue;
                }
                if (!always(x) && (i->op == Op::Store || !read_anyway(i))) return false;
                i64 size = is_int_ty(i->mem) ? i64(ty_size(i->mem)) : 0;
                Step s;
                if (!size || !step_of(i->ops[0], &s)) return false;
                if (i->op == Op::Load && !is_int_ty(i->ty)) return false;
                if (!s.c) {
                    if (i->op == Op::Store || !always(x)) return false;
                    fixed_.push_back({i, nullptr});
                    continue;
                }
                if (i->op == Op::Store && !is_int_ty(i->ops[1]->ty)) return false;
                if (s.by) {
                    if (s.c < 0 || size % s.c) return false;
                    bool known = false;
                    for (Stride& k : strides_)
                        if (k.by == s.by) known = k.must_be == size / s.c ? true : (k.must_be = -1, true);
                    if (!known) strides_.push_back({s.by, size / s.c});
                } else if (s.c != size * unroll_) {
                    if (!accesses_.empty() || s.c < 0 || s.c % size || s.c > 8 * size || !std::has_single_bit(u64(s.c / size))) return false;
                    unroll_ = int(s.c / size);
                }
                narrowest = min(narrowest, size), widest = max(widest, size);
                stores += i->op == Op::Store;
                accesses_.push_back({i, nullptr, nullptr});
            }
        }
        for (const Stride& k : strides_)
            if (k.must_be < 0) return false;
        if (accesses_.empty() || (!stores && results_.empty()) || fixed_.size() > 32) return false;
        if (unroll_ > 1 && !match_unrolled()) return false;
        int lanes = !results_.empty() ? int(max(i64{16} / narrowest, min(i64{16}, i64{32} / narrowest)))
            : int(narrowest == 1 ? 16 : 32 / narrowest);
        const bool extremes = !stores && !results_.empty() && std::ranges::all_of(results_, [](const Result& r) { return r.op == Op::Select; });
        // Short sums wait for the previous one, so more of them at a time are faster.
        const bool sums = !stores && narrowest >= 4 && unroll_ == 1 && blocks_.size() == 1 && results_.size() == 1 && results_[0].op != Op::Select
            && none_of(b->insts, [](const Inst* i) { return i->op == Op::Mul; });
        if (extremes) lanes = 16;
        else if (sums) lanes = int(64 / narrowest);
        if (lanes < unroll_) return false;
        i64 trips = constant_trips() * unroll_; // in lanes
        while (trips > 0 && trips < lanes && lanes > max(4, unroll_)) lanes /= 2;
        if ((trips > 0 && trips < lanes) || lanes * narrowest < 8) return false;
        lanes_ = lanes, rest_ = trips > 0 ? trips % lanes : lanes - unroll_;
        return build(lanes) && order_allows() && find_live_out();
    }
    // The graph for so many lanes. False: something has no node, or it isn't worth it.
    bool build(int lanes) {
        g_.emplace(f_, lanes);
        values_.clear();
        for (Result& r : results_) r.terms.clear();
        for (Access& a : accesses_)
            if (a.i->op == Op::Load) {
                a.node = g_->node(VKind::Load, a.i->ty);
                a.node->scalar = a.i;
                Interval r = loaded(a.i);
                a.node->lo = r.lo, a.node->hi = r.hi;
            }
        for (Pending& p : pending_) {
            VNode* n = g_->number(value(p.term));
            if (n && p.when.c) {
                VNode* c = g_->mask_of(value(p.when.c));
                Op op = results_[p.result].op;
                VNode* none = g_->splat(IRBuilder(f_).at_index(f_.blocks[0], 0).constant(n->ty, op == Op::And ? -1 : 0));
                n = !c ? nullptr : p.when.t ? g_->select(n->ty, c, n, none) : g_->select(n->ty, c, none, n);
            }
            if (!n) return false;
            g_->use(n);
            results_[p.result].terms.push_back({n, p.minus});
        }
        for (Access& a : accesses_)
            if (a.i->op == Op::Store && !a.part) {
                a.value = clipped(*g_, a.i->ops[1], int(ty_size(a.i->mem)) * 8, [&](Inst* o) { return value(o); });
                if (!a.value) a.value = g_->number(value(a.i->ops[1]));
                if (!a.value) return false;
                g_->use(a.value, int(ty_size(a.i->mem)) * 8);
            }
        if (wraps_.size() > 6) return false;
        for (const Wrap& w : wraps_)
            if (w.step.by && none_of(strides_, [&](const Stride& k) { return k.by == w.step.by; })) return false;
        if (!g_->choose_widths()) return false;
        int scalar = 0, vector = g_->cost() + 2;
        for (const Block* x : blocks_)
            for (const Inst* i : x->insts) scalar += i->op != Op::Phi && i->op != Op::Const && i->op != Op::Br;
        for (const Access& a : accesses_) vector += a.i->op == Op::Store && !a.part ? g_->registers(int(ty_size(a.i->mem))) : 0;
        for (const Result& r : results_)
            vector += int(r.terms.size()) * g_->registers(r.phi->ty == Ty::I64 ? 8 : 4);
        return vector * 2 <= scalar * iterations(lanes);
    }
    // Whether every iteration reads or writes the address of a load that not every iteration comes to.
    bool read_anyway(const Inst* l) const {
        Sum p;
        add_terms(l->ops[0], 1, &p);
        for (const Block* x : blocks_)
            for (const Inst* i : x->insts)
                if ((i->op == Op::Load || i->op == Op::Store) && always(x) && i->mem == l->mem) {
                    Sum q;
                    add_terms(i->ops[0], 1, &q);
                    if (p == q && p.c == q.c) return true;
                }
        return false;
    }
    i64 constant_trips() const {
        i64 least = 0;
        for (const Test& t : tests_) {
            i64 l = 0, r = 0;
            if (!first_value(t.left, &l) || !first_value(t.right, &r)) continue;
            i64 n = max(l - r + t.slack, i64{0}) / max(t.step, i64{1}) + 1;
            least = least ? min(least, n) : n;
        }
        return least;
    }
    // The value at the end of the first iteration, if constant.
    bool first_value(const Inst* x, i64* v, int depth = 0) const {
        if (x->is_const()) return *v = const_imm(x->ty, x->imm), *v > INT32_MIN && *v < INT32_MAX;
        if (!inside(x) || depth > 6) return false;
        i64 a = 0, b = 0;
        if (x->op == Op::Phi) return first_value(x->ops[pre_idx_], v, depth + 1);
        if (x->op == Op::Trunc || x->op == Op::SExt) return first_value(x->ops[0], v, depth + 1);
        if (x->op != Op::Add && x->op != Op::Sub) return false;
        if (!first_value(x->ops[0], &a, depth + 1) || !first_value(x->ops[1], &b, depth + 1)) return false;
        *v = x->op == Op::Add ? a + b : a - b;
        return true;
    }

    // An address as a sum of terms, to compare two of them.
    struct Sum {
        Vec<Pair<const Inst*, i64>> terms;
        i64 c = 0;
        bool operator==(const Sum& o) const { return terms == o.terms; }
    };
    void add_terms(const Inst* x, i64 k, Sum* s, int depth = 0) const {
        if (x->is_const()) return void(s->c += x->imm * k);
        if (depth < 8 && x->ty == Ty::I64) {
            if (x->op == Op::Add) return add_terms(x->ops[0], k, s, depth + 1), add_terms(x->ops[1], k, s, depth + 1);
            if (x->op == Op::Sub) return add_terms(x->ops[0], k, s, depth + 1), add_terms(x->ops[1], -k, s, depth + 1);
            if (x->op == Op::Shl && x->ops[1]->is_const() && x->ops[1]->imm < 8)
                return add_terms(x->ops[0], k << x->ops[1]->imm, s, depth + 1);
        }
        for (auto& [i, n] : s->terms)
            if (i == x) return void(n += k);
        s->terms.push_back({x, k});
        stable_sort(s->terms, [](const auto& p, const auto& q) { return p.first->id < q.first->id; });
    }
    struct Apart { // to be tested before the loop
        const Inst *store, *other; // the one with the lowest address, of several with the same base
        Sum from, at;              // their addresses
        bool ahead;                // enough if the other starts at or after the store
        bool fixed;                // the other stays where it is
        i64 more = 0;              // the others that this stands for reach so many bytes further
    };
    Vec<Apart> apart_;
    bool keep_apart(const Inst* st, const Inst* o, Sum at, bool ahead, bool fixed) {
        Sum from;
        add_terms(st->ops[0], 1, &from);
        for (const Apart& a : apart_) { // the same two arrays, seen from the other one's store
            const i64 d = from.c - a.at.c;
            if (!fixed && !a.fixed && !a.ahead && a.store->mem == o->mem && a.other->mem == st->mem && a.from == at && a.from.c == at.c
                && a.at == from && d >= 0 && d <= a.more)
                return true;
        }
        for (Apart& a : apart_) {
            if (a.store != st || a.fixed != fixed || a.other->mem != o->mem || !(a.at == at)) continue;
            const i64 d = at.c - a.at.c;
            if (d > 256 || d < -256) continue;
            a.more = d < 0 ? a.more - d : max(a.more, d);
            a.ahead &= ahead;
            if (d < 0) a.other = o, a.at = std::move(at);
            return true;
        }
        apart_.push_back({st, o, std::move(from), std::move(at), ahead, fixed});
        return apart_.size() <= 6;
    }
    // Whether a load of unrolled code, d bytes from the first store of a group, still reads what it did.
    bool unrolled_order(usize s, usize x, i64 d) const {
        const Access &st = accesses_[s], &l = accesses_[x];
        const i64 size = i64(ty_size(st.i->mem)), n = d / size;
        if (d < 0 || d % size || l.i->op == Op::Store || (l.node->users && x > s)) return false;
        return n >= unroll_ || std::ranges::any_of(accesses_, [&](const Access& a) {
            return a.group == st.group && a.part == n && &a > &l;
        });
    }
    bool order_allows() {
        apart_.clear();
        for (usize s = 0; s < accesses_.size(); ++s) {
            if (accesses_[s].i->op != Op::Store || accesses_[s].part) continue;
            for (auto& [l, unused] : fixed_) {
                const Inst* st = accesses_[s].i;
                if (tbaa_disjoint(st, l) || distinct_objects(f_, st->ops[0], l->ops[0])) continue;
                Sum q;
                add_terms(l->ops[0], 1, &q);
                if (!keep_apart(st, l, std::move(q), false, true)) return false;
            }
            const Inst* st = accesses_[s].i;
            for (usize x = 0; x < accesses_.size(); ++x) {
                const Inst* o = accesses_[x].i;
                if (x == s || (o->op == Op::Store && (x < s || accesses_[x].part))) continue;
                if (tbaa_disjoint(st, o) || distinct_objects(f_, st->ops[0], o->ops[0])) continue;
                Sum p, q;
                add_terms(st->ops[0], 1, &p), add_terms(o->ops[0], 1, &q);
                i64 size = i64(ty_size(st->mem)), osize = i64(ty_size(o->mem));
                bool before = o->op == Op::Load && x < s && size == osize && unroll_ == 1;
                if (p == q && size == osize) {
                    i64 d = q.c - p.c, far = size * g_->lanes();
                    if (d >= far || d <= -far) continue;
                    if (unroll_ > 1 ? unrolled_order(s, x, d) : o->op == Op::Load && (d == 0 || (before && d > 0))) continue;
                    return false;
                }
                if (!keep_apart(st, o, std::move(q), before, false)) return false;
            }
        }
        return true;
    }
    bool find_live_out() {
        auto known = [&](const Inst* v) {
            for (const Counter& c : counters_)
                if (v == c.phi || v == c.next) return true;
            for (const Result& r : results_)
                if (v == r.last) return true;
            return false;
        };
        bool ok = true;
        for (Block* x : f_.blocks) {
            if (contains(blocks_, x)) continue;
            for (Inst* i : x->insts)
                for (Inst* o : i->ops)
                    if (inside(o) && !o->is_const()) {
                        ok &= known(o);
                        if (none_of(live_out_, [&](const auto& p) { return p.first == o; })) live_out_.push_back({o, nullptr});
                    }
        }
        return ok;
    }

    bool copy_moves(const Inst* x) const {
        Step s;
        return step_of(x, &s) && s.c != 0;
    }
    // Copies a scalar computation of the loop. A value that has a copy in `made` is that.
    Inst* copy(Inst* x, Vec<Pair<const Inst*, Inst*>>& made, const IRBuilder& at) {
        if (!inside(x)) return x;
        for (auto& [i, n] : made)
            if (i == x) return n;
        IRBuilder b = at;
        if (x->is_const()) return b.entry_const(x->ty, x->imm);
        Vec<Inst*> ops;
        for (Inst* o : x->ops) ops.push_back(copy(o, made, at));
        if (x->op == Op::Add && ops[0]->is_const() && ops[1]->is_const())
            return b.entry_const(x->ty, i64(u64(ops[0]->imm) + u64(ops[1]->imm)));
        Inst* n = b.make(x->op, x->ty, {});
        set_operands(n, ops.begin(), ops.end());
        n->imm = x->imm, n->mem = x->mem;
        made.push_back({x, n});
        return n;
    }

    using Scalars = Vec<Pair<const Inst*, Inst*>>;
    // One iteration in vectors, with the counters as `scalars` says. Combines the registers `acc` of the results with new terms.
    void iteration(IRBuilder& vb, Scalars& scalars, Vec<Vec<Inst*>>& acc) {
        NeonGraph& g = *g_;
        g.each_ramp([&](VNode* n) { n->scalar = copy(n->scalar, scalars, vb); });
        auto at = [&](Inst* base, i64 off) { return off ? vb.make(Op::Add, Ty::I64, {base, vb.entry_const(Ty::I64, off)}) : base; };
        for (Access& a : accesses_) {
            Inst* base = copy(a.i->ops[0], scalars, vb);
            int w = int(ty_size(a.i->mem)), regs = g.registers(w), bytes = g.lanes() * w;
            Ty t = bytes == 4 ? Ty::F32 : bytes == 8 ? Ty::F64 : Ty::V128;
            if (a.i->op == Op::Load) {
                if (!a.node->users) continue;
                Vec<Inst*>& out = a.node->parts[log2_of(w)];
                for (int k = 0; k < regs; ++k) {
                    Inst* l = vb.load(t, t, at(base, 16 * k));
                    l->tbaa = a.i->tbaa;
                    out.push_back(t != Ty::V128 ? vb.make(Op::Bitcast, Ty::V128, {l}) : l);
                }
            } else if (!a.part) {
                const Vec<Inst*> x = g.get(a.value, w);
                for (int k = 0; k < regs; ++k) {
                    Inst* y = t != Ty::V128 ? vb.make(Op::Bitcast, t, {x[usize(k)]}) : x[usize(k)];
                    vb.store(t, at(base, 16 * k), y)->tbaa = a.i->tbaa;
                }
            }
        }
        for (usize i = 0; i < results_.size(); ++i) {
            const Result& r = results_[i];
            int w = r.phi->ty == Ty::I64 ? 8 : 4;
            for (auto& [n, minus] : r.terms) {
                if (r.op == Op::Add) {
                    g.accumulate(acc[i], n, w, minus);
                    continue;
                }
                const Vec<Inst*> x = g.get(n, w);
                for (usize k = 0; k < x.size(); ++k) acc[i][k] = g.vop(combining_insn(r), acc[i][k], x[k]);
            }
        }
    }
    // Fewer lanes, for what the vector loop leaves: half as many each time.
    Vec<int> steps_for_rest() {
        Vec<int> steps;
        for (int l = lanes_ / 2; l >= max(4, unroll_) && rest_ >= 4 && build(l) && g_->cost() <= 32; l /= 2) steps.push_back(l);
        if (!build(lanes_)) fatal("internal: a vector loop that is no longer one");
        return steps;
    }

    void transform() {
        Block *guard = f_.new_block(), *v = f_.new_block(), *m = f_.new_block();
        v->vector_loop = true;
        pre_->succs.replace(b_, guard);
        guard->preds = {pre_};
        auto gb = IRBuilder(f_).before_terminator(guard);
        for (auto& [l, before] : fixed_) {
            Vec<Pair<const Inst*, Inst*>> made;
            for (Inst* p : b_->phis()) made.push_back({p, p->ops[pre_idx_]});
            before = copy(l, made, gb);
            before->tbaa = l->tbaa, before->mem_signed = l->mem_signed;
        }
        const Vec<int> steps = steps_for_rest();
        NeonGraph& g = *g_;
        const i64 lanes = g.lanes(), least = steps.empty() ? lanes : steps.back(), each = iterations(lanes);
        auto k64 = [&](i64 c) { return gb.entry_const(Ty::I64, c); };
        auto wide = [&](Inst* x) { return x->ty == Ty::I64 ? x : gb.make(Op::SExt, Ty::I64, {x}); };
        Vec<Pair<const Inst*, Inst*>> first;
        for (Inst* p : b_->phis()) first.push_back({p, p->ops[pre_idx_]});
        // how many iterations there are, less one
        Inst *count = nullptr, *ok = nullptr;
        auto require = [&](Inst* c) { ok = ok ? gb.make(Op::And, Ty::I32, {ok, c}) : c; };
        for (const Test& t : tests_) {
            Inst *l = copy(t.left, first, gb), *r = copy(t.right, first, gb), *n = nullptr;
            if (t.step && !(t.uns && l->ty == Ty::I64)) {
                const bool narrow = l->ty == Ty::I32;
                auto small = [](const Inst* x) { Interval y = range_of(x); return y.lo >= INT32_MIN && y.hi <= INT32_MAX; };
                const i64 top = !narrow ? INT64_MAX : t.uns ? i64{UINT32_MAX} : i64{INT32_MAX}, bottom = narrow ? i64{INT32_MIN} : INT64_MIN;
                const bool up = copy_moves(t.right);
                Inst* end = up ? l : r;
                const bool passes = t.wraps && !(end->is_const() && const_imm(end->ty, end->imm) > -65536 && const_imm(end->ty, end->imm) < 65536);
                const bool apart = !narrow && !(small(l) && small(r));
                auto as_long = [&](Inst* x) { return narrow && t.uns ? gb.make(Op::ZExt, Ty::I64, {x}) : wide(x); };
                if (apart) require(gb.make(Op::Sge, Ty::I32, {l, r}));
                l = as_long(l), r = as_long(r);
                if (passes) require(up ? gb.make(Op::Sle, Ty::I32, {l, k64(top - t.slack)}) : gb.make(Op::Sge, Ty::I32, {r, k64(bottom + t.slack)}));
                n = gb.make(Op::Add, Ty::I64, {gb.make(Op::Sub, Ty::I64, {l, r}), k64(t.slack)});
                n = gb.make(Op::Sar, Ty::I64, {n, k64(log2_of(int(t.step)))});
            } else if (t.step) {
                // If the end is so high that adding to it wraps around, it is below the start, or there seem to be fewer
                // iterations than `least`.
                if (t.slack) l = gb.make(Op::Add, Ty::I64, {l, k64(t.slack)});
                n = gb.make(Op::Sub, Ty::I64, {l, r});
                require(gb.make(Op::Uge, Ty::I32, {l, r}));
                if (t.step > 1) n = gb.make(Op::Shr, Ty::I64, {n, k64(log2_of(int(t.step)))});
            } else if (t.exact && l->ty == Ty::I32) {
                n = gb.make(Op::ZExt, Ty::I64, {gb.make(Op::Sub, Ty::I32, {l, r})});
            } else if (t.uns) {
                n = gb.make(Op::Sub, Ty::I64, {gb.make(Op::ZExt, Ty::I64, {l}), gb.make(Op::ZExt, Ty::I64, {r})});
            } else {
                auto small = [](const Inst* x) { Interval y = range_of(x); return y.lo >= INT32_MIN && y.hi <= INT32_MAX; };
                if (l->ty == Ty::I64 && !t.exact && !(small(l) && small(r))) require(gb.make(Op::Sge, Ty::I32, {l, r}));
                n = gb.make(Op::Sub, Ty::I64, {wide(l), wide(r)});
            }
            if (t.slack && !t.step) n = gb.make(Op::Add, Ty::I64, {n, k64(t.slack)});
            require(gb.make(Op::Sge, Ty::I32, {n, k64(iterations(least) - 1)}));
            count = count ? gb.select(gb.make(Op::Slt, Ty::I32, {n, count}), n, count) : n;
        }
        Inst* less_one = count;
        count = gb.make(Op::Add, Ty::I64, {count, k64(1)});
        for (const Counter& c : counters_) // the first step must not wrap around either
            if (Inst* from = c.phi->ops[pre_idx_]; c.tested && from->ty == Ty::I32 && !(from->is_const() && from->imm >= 0 && from->imm < INT32_MAX))
                require(gb.make(c.tested == 1 ? Op::Slt : Op::Ult, Ty::I32, {from, gb.make(Op::Add, Ty::I32, {from, gb.entry_const(Ty::I32, 1)})}));
        for (const Stride& s : strides_) require(gb.make(Op::Eq, Ty::I32, {s.by, gb.entry_const(s.by->ty, s.must_be)}));
        for (const Wrap& w : wraps_) {
            i64 c = w.step.c;
            for (const Stride& k : strides_)
                if (k.by == w.step.by) c *= k.must_be;
            Op ext = w.sign ? Op::SExt : Op::ZExt;
            Inst* from = gb.make(ext, Ty::I64, {copy(w.x, first, gb)});
            Inst* to = gb.make(Op::Add, Ty::I64, {from, gb.make(Op::Mul, Ty::I64, {count, k64(c)})});
            require(gb.make(Op::Eq, Ty::I32, {to, gb.make(ext, Ty::I64, {gb.make(Op::Trunc, Ty::I32, {to})})}));
        }
        for (const Apart& a : apart_) {
            i64 size = i64(ty_size(a.store->mem)), osize = i64(ty_size(a.other->mem));
            Inst *s = copy(a.store->ops[0], first, gb), *o = copy(a.other->ops[0], first, gb);
            auto end = [&](Inst* p, i64 n) { return gb.make(Op::Add, Ty::I64, {p, gb.make(Op::Mul, Ty::I64, {count, k64(n * unroll_)})}); };
            auto far = [&](Inst* p) {
                if (!a.fixed) p = end(p, osize);
                const i64 more = a.more + (a.fixed ? osize : 0);
                return more ? gb.make(Op::Add, Ty::I64, {p, k64(more)}) : p;
            };
            Inst* after = gb.make(Op::Uge, Ty::I32, {o, a.ahead ? s : end(s, size)});
            require(gb.make(Op::Or, Ty::I32, {after, gb.make(Op::Ule, Ty::I32, {far(o), s})}));
        }
        Inst* done = gb.make(Op::And, Ty::I64, {count, k64(-each)});
        Block* first_step = steps.empty() ? nullptr : f_.new_block();
        Block* enough = guard; // where the vector loop starts
        if (first_step) {
            enough = f_.new_block();
            gb.end(ok, enough, b_);
            enough->preds = {guard};
            IRBuilder eb(f_, enough);
            eb.end(eb.make(Op::Sge, Ty::I32, {less_one, k64(each - 1)}), v, first_step);
        } else {
            gb.end(ok, v, b_);
        }
        b_->preds.set(pre_idx_, guard);

        Vec<Inst*> seq;
        g.begin(v, &seq, guard);
        auto vb = IRBuilder(f_).collect(v, seq);
        Vec<Inst*> phis;
        auto phi = [&](Ty t, Inst* from) {
            Inst* p = f_.new_inst(Op::Phi, t);
            p->ops = {from};
            phis.push_back(p);
            return p;
        };
        Scalars scalars;
        Vec<Inst*> counters, ends;
        for (const Counter& c : counters_) {
            Inst* p = phi(c.phi->ty, c.phi->ops[pre_idx_]);
            scalars.push_back({c.phi, p}), counters.push_back(p);
            Inst* n = c.phi->ty == Ty::I64 ? done : gb.make(Op::Trunc, Ty::I32, {done});
            if (c.step != 1) n = gb.make(Op::Mul, c.phi->ty, {n, gb.entry_const(c.phi->ty, c.step)});
            ends.push_back(gb.make(Op::Add, c.phi->ty, {c.phi->ops[pre_idx_], n}));
        }
        Inst* zero = nullptr;
        Vec<Inst*> none; // what the registers of each result start with
        for (Result& r : results_) {
            int w = r.phi->ty == Ty::I64 ? 8 : 4;
            Inst* from = nullptr;
            if (r.op == Op::Select) from = g.vop(gb, ArmForm::FromGpr, Neon::dup[log2_of(w)], {r.phi->ops[pre_idx_]});
            else if (r.op == Op::And) from = g.vop(gb, ArmForm::FromGpr, Neon::dup[3], {k64(-1)});
            else from = zero = zero ? zero : g.vop(gb, ArmForm::FromGpr, Neon::dup[3], {k64(0)});
            none.push_back(from);
            for (int k = 0; k < g.registers(w); ++k) r.acc.push_back(phi(Ty::V128, from));
        }
        Vec<Vec<Inst*>> updated;
        for (const Result& r : results_) updated.push_back(r.acc);
        iteration(vb, scalars, updated);
        Vec<Inst*> next;
        for (usize k = 0; k < counters_.size(); ++k)
            next.push_back(vb.make(Op::Add, counters[k]->ty, {counters[k], vb.entry_const(counters[k]->ty, counters_[k].step * each)}));
        Inst* more = vb.make(Op::Ne, Ty::I32, {next[0], ends[0]});
        usize p = 0;
        for (Inst* n : next) add_operand(phis[p++], n);
        for (const auto& u : updated)
            for (Inst* x : u) add_operand(phis[p++], x);
        for (Inst* x : phis) v->append(x);
        for (Inst* x : seq) v->append(x);
        IRBuilder(f_, v).end(more, v, m);
        v->preds = {enough, v};
        m->preds = {v};

        // what the vector code leaves: for the scalar loop, which does the rest, or for the code behind it
        struct Leave {
            Block* from;
            Vec<Pair<Inst*, Inst*>> values;
            Inst* operator()(Inst* x) const {
                for (auto& [i, n] : values)
                    if (i == x) return n;
                return x;
            }
        };
        Vec<Leave> leaves;
        auto leave = [&](Block* from, const Vec<Inst*>& counted, const Vec<Vec<Inst*>>& acc) {
            IRBuilder mb(f_, from);
            Leave l{from, {}};
            for (usize k = 0; k < counters_.size(); ++k) {
                const Counter& c = counters_[k];
                l.values.push_back({c.next, counted[k]});
                if (any_of(live_out_, [&](const auto& o) { return o.first == c.phi; }))
                    l.values.push_back({c.phi, mb.make(Op::Sub, c.phi->ty, {counted[k], mb.entry_const(c.phi->ty, c.step)})});
            }
            for (usize k = 0; k < results_.size(); ++k) l.values.push_back({results_[k].last, combined(results_[k], acc[k], mb)});
            leaves.push_back(std::move(l));
        };
        auto left_over = [&](Block* at, i64 of) {
            IRBuilder b(f_, at);
            return b.make(Op::Ne, Ty::I32, {b.make(Op::And, Ty::I64, {count, k64(iterations(of) - 1)}), k64(0)});
        };
        for (usize k = 0; k < results_.size(); ++k) updated[k] = unused_dropped(results_[k], updated[k], 0);
        Vec<Inst*> at_end = ends;
        i64 last = lanes;
        if (first_step) {
            // One register for each result goes through the steps.
            IRBuilder lb(f_, m);
            Vec<Inst*> acc, start;
            for (usize k = 0; k < results_.size(); ++k) acc.push_back(folded(results_[k], updated[k], lb)), updated[k] = {acc[k]};
            Block* all_done = f_.new_block();
            lb.end(left_over(m, lanes), first_step, all_done);
            all_done->preds = {m};
            leave(all_done, ends, updated);
            IRBuilder(f_, all_done).end(nullptr, exit_);
            for (const Counter& c : counters_) start.push_back(c.phi->ops[pre_idx_]);
            Block* join = first_step;
            join->preds = {enough, m};
            auto merge = [&](Vec<Inst*>& to, const Vec<Inst*>& without) {
                for (usize k = 0; k < to.size(); ++k) to[k] = IRBuilder(f_, join).make(Op::Phi, to[k]->ty, {without[k], to[k]});
            };
            merge(at_end, start), merge(acc, none);
            for (int l : steps) {
                if (!build(l)) fatal("internal: a vector step that is no longer one");
                last = l;
                Block *x = f_.new_block(), *behind = f_.new_block();
                IRBuilder jb(f_, join);
                jb.end(jb.make(Op::Ne, Ty::I32, {jb.make(Op::And, Ty::I64, {count, k64(iterations(l))}), k64(0)}), x, behind);
                x->preds = {join}, behind->preds = {join, x};
                Vec<Inst*> code;
                g_->begin(x, &code, guard);
                auto xb = IRBuilder(f_).collect(x, code);
                Scalars now;
                for (usize k = 0; k < counters_.size(); ++k) now.push_back({counters_[k].phi, at_end[k]});
                Vec<Vec<Inst*>> sums;
                for (usize k = 0; k < results_.size(); ++k) {
                    sums.push_back(Vec<Inst*>(usize(g_->registers(results_[k].phi->ty == Ty::I64 ? 8 : 4)), none[k]));
                    sums[k][0] = acc[k], results_[k].acc = sums[k];
                }
                iteration(xb, now, sums);
                Vec<Inst*> counted, combined;
                for (usize k = 0; k < counters_.size(); ++k)
                    counted.push_back(xb.make(Op::Add, at_end[k]->ty, {at_end[k], xb.entry_const(at_end[k]->ty, counters_[k].step * iterations(l))}));
                for (usize k = 0; k < results_.size(); ++k) combined.push_back(folded(results_[k], unused_dropped(results_[k], sums[k], 1), xb));
                for (Inst* i : code) x->append(i);
                IRBuilder(f_, x).end(nullptr, behind);
                join = behind;
                merge(counted, at_end), merge(combined, acc);
                at_end = counted, acc = combined;
            }
            m = join;
            for (usize k = 0; k < results_.size(); ++k) updated[k] = {acc[k]};
        }
        leave(m, at_end, updated);
        for (Inst* q : b_->phis()) add_operand(q, leaves.back()(q->ops[back_idx_]));
        usize old = pred_index(exit_, exiting_[0]);
        bool only = exit_->preds.size() == exiting_.size();
        for (const Leave& l : leaves) {
            for (Inst* q : exit_->phis()) add_operand(q, l(q->ops[old]));
            exit_->preds.push_back(l.from);
        }
        IRBuilder(f_, m).end(left_over(m, last), b_, exit_);
        b_->preds.push_back(m);
        b_->few_left = last <= 4 && strides_.empty();
        if (!only) return;
        for (auto& [x, unused] : live_out_) {
            Vec<Pair<Inst*, usize>> uses;
            for (Block* o : f_.blocks) {
                if (contains(blocks_, o) || o == m || o == v || o == guard) continue;
                for (Inst* i : o->insts)
                    for (usize k = 0; k < i->ops.size(); ++k)
                        if (i->ops[k] == x && !(o == exit_ && i->op == Op::Phi)) uses.push_back({i, k});
            }
            if (uses.empty()) continue;
            Inst* q = IRBuilder(f_).at_index(exit_, 0).make(Op::Phi, x->ty, {});
            for (const Block* from : exit_->preds) {
                Inst* y = x;
                for (const Leave& l : leaves)
                    if (l.from == from) y = l(x);
                add_operand(q, y);
            }
            for (auto& [i, k] : uses) set_operand(i, k, q);
        }
    }
    static u32 extreme_insn(const Result& r) {
        return r.uns ? (r.is_max ? Neon::umax : Neon::umin) : r.is_max ? Neon::smax : Neon::smin;
    }
    u32 combining_insn(const Result& r) const {
        return r.op == Op::And ? Neon::and_ : r.op == Op::Or ? Neon::orr : r.op == Op::Xor ? Neon::eor
            : NeonGraph::sized(r.op == Op::Select ? extreme_insn(r) : Neon::add, r.phi->ty == Ty::I64 ? 8 : 4);
    }
    // Without the registers, from the k-th, that no term of a sum used: they are zero.
    static Vec<Inst*> unused_dropped(const Result& r, Vec<Inst*> acc, usize k) {
        usize n = k;
        for (; k < acc.size(); ++k)
            if (r.op != Op::Add || acc[k] != r.acc[k]) acc[n++] = acc[k];
        acc.resize(n);
        return acc;
    }
    Inst* folded(const Result& r, Vec<Inst*> acc, IRBuilder& b) {
        for (usize n = acc.size(); n > 1; n = (n + 1) / 2)
            for (usize k = 0; k < n / 2; ++k) {
                acc[k] = g_->vop(b, ArmForm::Binary, combining_insn(r), {acc[2 * k], acc[2 * k + 1]});
                if (n % 2 && k + 1 == n / 2) acc[k + 1] = acc[n - 1];
            }
        return acc[0];
    }
    // One value from the lanes of a result and what it was before the loop.
    Inst* combined(const Result& r, const Vec<Inst*>& acc, IRBuilder& mb) {
        NeonGraph& g = *g_;
        int w = r.phi->ty == Ty::I64 ? 8 : 4;
        Inst *before = r.phi->ops[pre_idx_], *x = folded(r, acc, mb);
        if (r.op == Op::Select) return g.to_scalar(mb, g.vop(mb, ArmForm::Unary, g.sized(r.uns ? (r.is_max ? Neon::umaxv : Neon::uminv) : r.is_max ? Neon::smaxv : Neon::sminv, w), {x}), w);
        if (r.op == Op::Add) {
            Inst* s = g.vop(mb, ArmForm::Unary, w == 8 ? Neon::addp_d : g.sized(Neon::addv, w), {x});
            return mb.make(Op::Add, r.phi->ty, {before, g.to_scalar(mb, s, w)});
        }
        x = mb.make(r.op, Ty::I64, {g.to_scalar(mb, x, 8), g.to_scalar(mb, x, 8, Neon::umov_d1)});
        if (w == 4) x = mb.make(Op::Trunc, Ty::I32, {mb.make(r.op, Ty::I64, {x, mb.make(Op::Shr, Ty::I64, {x, mb.entry_const(Ty::I64, 32)})})});
        return mb.make(r.op, r.phi->ty, {before, x});
    }
};

// A loop whose body has a loop inside: lanes are the iterations of the outer one, as in
//     for (i = 0; i < w; i++) { int s = 64; for (j = 0; j < n; j++) s += rows[j][i] * f[j]; d[i] = s >> 7; }
// The inner loop stays, with the same control. What is the same for every i (rows[j], f[j]) stays scalar in it. It is
// tried where the inner loop itself is none for NeonLoops, and sums keep their order, so they need no additions across.
//
// The rows are only known when the inner loop reads them. So a copy of it, with the scalar code alone, first looks
// whether any of what it reads lies in what the outer loop writes. It reads nothing that the first iteration does not.
class NeonNests {
   public:
    explicit NeonNests(Function& f) : f_(f), loops_(f) {}
    bool run() {
        bool changed = false;
        for (usize k = 0, n = f_.blocks.size(); k < n; ++k)
            if (match(f_.blocks[k])) transform(), changed = true;
        return changed;
    }

   private:
    enum Home : int { H, P, I, L, Homes }; // the header, a block before the inner loop, that loop, and what follows it
    struct Counter {
        Inst *phi, *next;
        i64 step;
    };
    struct Read {
        Inst* load;
        int home;
        enum Kind : u8 { Same, Row, Lanes } kind; // the same for every i; neighboring elements; anything else, one by one
        bool check;
    };
    struct Carried { // a value of the inner loop with its own lanes
        Inst *phi, *next;
        VNode* start;
        int start_home;
        Vec<Pair<VNode*, bool>> terms; // next = phi + terms, or:
        VNode* whole = nullptr;
        Vec<Inst*> parts, out;
    };
    struct Merge { // a phi behind the inner loop
        Inst* phi;
        VNode* from[2]; // by the predecessor
        int home[2];
        Vec<Inst*> parts;
    };
    struct Given {
        VNode* node;
        Inst* x;
        VNode* there; // in the graph of the block that computes it
    };
    struct Copies { // of scalar code, for one of the blocks each
        Vec<Pair<const Inst*, Inst*>> made;
        Block* to[Homes];
        Vec<Inst*>* seq[Homes];
    };

    Function& f_;
    NeonLoops loops_;
    Block* at_[Homes] = {};
    Block *pre_ = nullptr, *exit_ = nullptr;
    usize pre_idx_ = 0, self_ = 0;
    bool guarded_ = false;
    Vec<Counter> counters_;
    const Counter* tested_ = nullptr;
    Inst *bound_ = nullptr, *store_ = nullptr;
    Vec<Read> reads_;
    Vec<u8> varies_; // by id: not the same for every i
    Vec<Carried> carried_;
    Vec<Merge> merges_;
    Optional<NeonGraph> g_[Homes];
    Vec<Pair<const Inst*, VNode*>> values_[Homes];
    Vec<Given> givens_[Homes];
    VNode* stored_ = nullptr;
    int lanes_ = 0;
    Vec<int> steps_; // a loop with so many lanes, and then perhaps one round with fewer

    int home(const Inst* i) const {
        for (int h = 0; h < Homes; ++h)
            if (at_[h] && i->block == at_[h]) return h;
        return -1;
    }
    bool inside(const Inst* i) const { return !i->is_const() && home(i) >= 0; }
    bool varies(const Inst* i) const { return inside(i) && varies_[usize(i->id)]; }
    static int size_of(Ty t) { return t == Ty::I64 ? 8 : 4; }

    bool match_shape(Block* b) {
        const Inst* t = b->terminator();
        if (b->vector_loop || b->preds.size() != 2 || b->succs.size() != 2 || !t || t->op != Op::CondBr
            || (b->succs[0] == b) == (b->succs[1] == b))
            return false;
        self_ = pred_index(b, b);
        Block *x = b->preds[1 - self_], *l = b->succs[b->succs[0] == b ? 1 : 0], *p = nullptr;
        if (x->preds.size() == 1 && x->succs.size() == 1 && x->preds[0]->succs.size() == 2 && contains(x->preds[0]->succs, l)) p = x, x = x->preds[0];
        guarded_ = x->succs.size() == 2;
        if (x == l || (p && !guarded_) || !x->terminator() || x->terminator()->op != (guarded_ ? Op::CondBr : Op::Br)) return false;
        if (guarded_ && (!contains(x->succs, l) || !contains(x->succs, p ? p : b))) return false;
        if (l->preds.size() != (guarded_ ? 2u : 1u) || l->succs.size() != 2 || l->succs[0] != x || !l->terminator()
            || l->terminator()->op != Op::CondBr || x->preds.size() != 2 || !contains(x->preds, l))
            return false;
        at_[H] = x, at_[P] = p, at_[I] = b, at_[L] = l;
        pre_idx_ = 1 - pred_index(x, l), pre_ = x->preds[pre_idx_], exit_ = l->succs[1];
        for (const Block* y : at_)
            if (y == exit_ || y == pre_) return false;
        return !pre_->vector_loop && std::ranges::count(pre_->succs, x) == 1;
    }

    // By how much a value grows with each i. False: not by a constant.
    bool step_of(const Inst* x, i64* s, int depth = 0) const {
        *s = 0;
        if (!varies(x)) return true;
        if (depth > 12) return false;
        i64 p = 0, q = 0;
        switch (x->op) {
            case Op::Phi:
                for (const Counter& c : counters_)
                    if (c.phi == x) return *s = c.step, true;
                return false;
            case Op::Add:
            case Op::Sub:
                if (!step_of(x->ops[0], &p, depth + 1) || !step_of(x->ops[1], &q, depth + 1)) return false;
                return x->op == Op::Add ? !__builtin_add_overflow(p, q, s) : !__builtin_sub_overflow(p, q, s);
            case Op::Shl:
            case Op::Mul:
                if (!x->ops[1]->is_const() || !step_of(x->ops[0], &p, depth + 1)) return false;
                return !__builtin_mul_overflow(p, x->op == Op::Mul ? x->ops[1]->imm : i64{1} << (x->ops[1]->imm & (x->ty == Ty::I64 ? 63 : 31)), s);
            case Op::Trunc: return step_of(x->ops[0], s, depth + 1);
            case Op::SExt:
            case Op::ZExt: { // of the counter that stays below the bound
                const Inst* y = x->ops[0];
                const Inst* from = tested_->phi->ops[pre_idx_];
                bool fine = y == tested_->phi || y == tested_->next;
                if (x->op == Op::SExt) fine |= y->op == Op::Add && y->nsw && y->ops[0] == tested_->phi && y->ops[1]->is_const();
                else fine &= from->is_const() && from->imm >= 0;
                return fine && step_of(y, s, depth + 1);
            }
            default: return false;
        }
    }
    // Whether a value is made of counters and of what comes from outside, without memory.
    bool from_counters(const Inst* x, int depth = 0) const {
        if (!inside(x)) return true;
        if (x->op == Op::Phi) return any_of(counters_, [&](const Counter& c) { return c.phi == x; });
        return depth < 12 && is_pure(x->op) && !is_vec_ty(x->ty) && none_of(x->ops, [&](const Inst* o) { return !from_counters(o, depth + 1); });
    }
    // base + x with a small x
    static bool small_table(const Inst* a, u64* most) {
        return a->op == Op::Add && (*most = known_umax(a->ops[1])) <= 65536;
    }

    bool match(Block* b) {
        if (!match_shape(b)) return false;
        counters_.clear(), reads_.clear(), store_ = nullptr, tested_ = nullptr;
        usize size = 0;
        for (const Block* x : at_) size += x ? x->insts.size() : 0;
        if (size > 120) return false;
        const usize back = 1 - pre_idx_;
        for (Inst* p : at_[H]->phis()) {
            Inst* n = p->ops[back];
            if ((p->ty != Ty::I32 && p->ty != Ty::I64) || n->op != Op::Add || home(n) < 0 || n->ops[0] != p || !n->ops[1]->is_const()) return false;
            counters_.push_back({p, n, n->ops[1]->imm});
        }
        const Inst* t = at_[L]->terminator()->ops[0];
        if (home(t) != L || (t->op != Op::Slt && t->op != Op::Ne) || inside(t->ops[1])) return false;
        for (const Counter& c : counters_)
            if (c.next == t->ops[0] && c.step == 1) tested_ = &c;
        if (!tested_) return false;
        bound_ = t->ops[1];
        varies_.assign(usize(f_.next_id), 0);
        for (const Counter& c : counters_) varies_[usize(c.phi->id)] = 1;
        for (bool more = true; more;) {
            more = false;
            for (const Block* x : at_)
                if (x)
                    for (const Inst* i : x->insts)
                        if (!varies_[usize(i->id)] && any_of(i->ops, [&](const Inst* o) { return varies(o); })) varies_[usize(i->id)] = 1, more = true;
        }
        if (varies(b->terminator()->ops[0]) || (guarded_ && varies(at_[H]->terminator()->ops[0]))) return false;
        for (int h = 0; h < Homes; ++h) {
            if (!at_[h]) continue;
            for (Inst* i : at_[h]->insts) {
                if (is_vec_ty(i->ty)) return false;
                if (i->op == Op::Store) {
                    i64 s = 0;
                    if (h != L || store_ || !is_int_ty(i->mem) || !is_int_ty(i->ops[1]->ty) || !from_counters(i->ops[0]) || !step_of(i->ops[0], &s)
                        || s != i64(ty_size(i->mem)))
                        return false;
                    store_ = i;
                } else if (i->op == Op::Load) {
                    reads_.push_back({i, h, Read::Same, true});
                } else if (i->op != Op::Phi && i->op != Op::Br && i->op != Op::CondBr && !is_pure(i->op)) {
                    return false;
                }
            }
        }
        if (!store_) return false;
        int others = 0;
        for (Read& r : reads_) {
            const Inst* l = r.load;
            const Inst* a = l->ops[0];
            i64 s = 0;
            if (varies(a)) {
                if (!is_int_ty(l->mem) || !is_int_ty(l->ty)) return false;
                if (step_of(a, &s) && s == i64(ty_size(l->mem))) r.kind = Read::Row;
                else if (r.home == I || r.home == P || !from_counters(a) || ++others > 1) return false;
                else r.kind = Read::Lanes;
            }
            if (tbaa_disjoint(store_, l) || distinct_objects(f_, store_->ops[0], a)) r.check = false;
            if (r.kind == Read::Row && l->mem == store_->mem && loops_.same_address(a, store_->ops[0])
                && (r.home != L || at_[L]->index_of(l) < at_[L]->index_of(store_)))
                r.check = false; // d[i] = f(d[i])
            if (u64 most; r.check && (r.home == H || r.home == L)
                && (!from_counters(a) || (r.kind == Read::Lanes && (!small_table(a, &most) || inside(a->ops[0])))))
                return false;
        }
        if (loops_.matches(b)) return false;
        for (const Block* x : f_.blocks)
            if (!contains(at_, x))
                for (const Inst* i : x->insts)
                    if (any_of(i->ops, [&](const Inst* o) { return inside(o); })) return false;
        const Inst* from = tested_->phi->ops[pre_idx_];
        i64 trips = from->is_const() && bound_->is_const() ? const_span(from, bound_) : -1;
        steps_.clear();
        for (int lanes = 16; lanes >= 4 && steps_.size() < 2; lanes /= 2) {
            if (trips >= 0 && trips < lanes) continue;
            if (!build(lanes)) {
                if (!steps_.empty()) break;
                continue;
            }
            steps_.push_back(lanes);
            if (trips >= 0) trips %= lanes;
        }
        return !steps_.empty();
    }

    // Whether another graph or this one gets the value as registers.
    const Carried* carried(const Inst* x) const {
        for (const Carried& c : carried_)
            if (x == c.phi || (x == c.next && !c.whole)) return &c;
        return nullptr;
    }
    const Merge* merge(const Inst* x) const {
        for (const Merge& m : merges_)
            if (m.phi == x) return &m;
        return nullptr;
    }
    VNode* value(int h, Inst* x) {
        for (auto& [i, n] : values_[h])
            if (i == x) return n;
        VNode* n = make(h, x);
        values_[h].push_back({x, n});
        return n;
    }
    VNode* make(int h, Inst* x) {
        if (!is_int_ty(x->ty)) return nullptr;
        NeonGraph& g = *g_[h];
        if (!varies(x)) {
            VNode* n = g.splat(x);
            n->here = inside(x);
            return n;
        }
        const bool registers = carried(x) || merge(x);
        if (registers || home(x) != h) {
            Interval r = all_of(x->ty);
            int w = size_of(x->ty);
            VNode* there = nullptr;
            if (!registers) {
                if (i64 s; step_of(x, &s)) return ramp(g, x, s);
                if (!(there = root(home(x), x))) return nullptr;
                r = {there->lo, there->hi}, w = min(w, width_for(r.lo, r.hi));
            }
            VNode* n = g.node(VKind::Given, x->ty);
            n->lo = r.lo, n->hi = r.hi, n->width = w;
            givens_[h].push_back({n, x, there});
            return n;
        }
        if (x->op == Op::Load) {
            VNode* n = g.node(VKind::Load, x->ty);
            Interval r = loaded(x);
            n->scalar = x, n->lo = r.lo, n->hi = r.hi;
            return n;
        }
        if (i64 s; step_of(x, &s)) return ramp(g, x, s);
        return x->op == Op::Phi ? nullptr : node_for(g, x, [&](Inst* o) { return value(h, o); });
    }
    static VNode* ramp(NeonGraph& g, Inst* x, i64 step) {
        VNode* n = g.node(VKind::Ramp, x->ty);
        Interval r = all_of(x->ty);
        n->scalar = x, n->imm = step, n->lo = r.lo, n->hi = r.hi;
        return n;
    }
    VNode* number(int h, VNode* n) { return g_[h]->number(n); }
    // A node that something outside its graph takes in full.
    VNode* root(int h, Inst* x) {
        VNode* n = number(h, value(h, x));
        if (n) g_[h]->use(n);
        return n;
    }

    // next = phi + x - y ...
    bool terms_of(Inst* x, const Inst* phi, bool minus, Vec<Pair<Inst*, bool>>* out, bool* found, int depth = 0) const {
        if (x == phi) return !minus && !std::exchange(*found, true);
        if (depth && !reaches(x, phi)) return out->push_back({x, minus}), true;
        if ((x->op != Op::Add && x->op != Op::Sub) || home(x) != I || depth > 16) return false;
        usize uses = 0;
        for (const Block* y : at_)
            uses += y ? uses_in(y, x) : 0;
        if (depth && uses != 1) return false;
        if (!depth && uses_in(at_[I], x) != 1) return false;
        return terms_of(x->ops[0], phi, minus, out, found, depth + 1)
            && terms_of(x->ops[1], phi, minus != (x->op == Op::Sub), out, found, depth + 1);
    }
    bool reaches(const Inst* x, const Inst* phi, int depth = 0) const {
        if (x == phi) return true;
        if (home(x) != I || x->op == Op::Phi || x->op == Op::Load) return false;
        return depth > 12 || any_of(x->ops, [&](const Inst* o) { return reaches(o, phi, depth + 1); });
    }

    bool build(int lanes) {
        lanes_ = lanes;
        carried_.clear(), merges_.clear();
        for (int h = 0; h < Homes; ++h) g_[h].emplace(f_, lanes), values_[h].clear(), givens_[h].clear();
        Vec<Vec<Pair<Inst*, bool>>> terms;
        for (Inst* p : at_[I]->phis()) {
            if (!varies(p)) continue;
            if (p->ty != Ty::I32 && p->ty != Ty::I64) return false;
            Carried c{p, p->ops[self_], nullptr, 0, {}};
            terms.push_back({});
            bool found = false;
            if (c.next == p || !terms_of(c.next, p, false, &terms.back(), &found) || !found) terms.back().clear(), c.whole = g_[I]->zero_node();
            carried_.push_back(std::move(c));
        }
        if (carried_.size() > 6) return false;
        for (Inst* p : at_[L]->phis())
            if (varies(p)) {
                if (p->ty != Ty::I32 && p->ty != Ty::I64) return false;
                merges_.push_back({p, {}, {}, {}});
            }
        for (usize k = 0; k < carried_.size(); ++k) {
            Carried& c = carried_[k];
            Inst* s = c.phi->ops[1 - self_];
            c.start_home = max(home(s), int(H));
            if (s->is_const()) c.start_home = H;
            if (!(c.start = root(c.start_home, s))) return false;
            if (c.whole && !(c.whole = root(I, c.next))) return false;
            for (auto& [x, minus] : terms[k]) {
                VNode* n = root(I, x);
                if (!n) return false;
                c.terms.push_back({n, minus});
            }
        }
        for (Merge& m : merges_)
            for (usize k = 0; k < m.phi->ops.size(); ++k) {
                m.home[k] = at_[L]->preds[k] == at_[I] ? I : H;
                if (!(m.from[k] = root(m.home[k], m.phi->ops[k]))) return false;
            }
        const int stored_bits = int(ty_size(store_->mem)) * 8;
        stored_ = clipped(*g_[L], store_->ops[1], stored_bits, [&](Inst* o) { return value(L, o); });
        if (!stored_) stored_ = number(L, value(L, store_->ops[1]));
        if (!stored_) return false;
        g_[L]->use(stored_, stored_bits);
        // values that a block takes from an earlier one were used there above, so all uses are known now
        int scalar[Homes] = {}, vector[Homes] = {};
        for (int h = 0; h < Homes; ++h) {
            if (!g_[h]->choose_widths()) return false;
            vector[h] = g_[h]->cost();
            if (!at_[h]) continue;
            for (const Inst* i : at_[h]->insts) {
                if (i->op == Op::Phi || i->op == Op::Const || i->op == Op::Br) continue;
                ++scalar[h];
                vector[h] += !varies(i) || h == L || (i->op == Op::Load && i->ops[0]->op != Op::Load);
            }
        }
        for (const Carried& c : carried_) vector[I] += int(max(c.terms.size(), usize{1})) * g_[I]->registers(size_of(c.phi->ty));
        for (const Read& r : reads_)
            if (r.kind == Read::Lanes) vector[r.home] += lanes * 4;
        auto all = [](const int* n) { return n[H] + n[P] + 3 * n[I] + n[L]; };
        return vector[I] * 2 <= scalar[I] * lanes && all(vector) * 2 <= all(scalar) * lanes;
    }

    IRBuilder in(Copies& c, int h) const { return IRBuilder(f_).collect(c.to[h], *c.seq[h]); }
    Inst* copy(Copies& c, Inst* x) {
        if (x->is_const()) return IRBuilder(f_).entry_const(x->ty, x->imm);
        const int h = home(x);
        if (h < 0) return x;
        for (auto& [i, n] : c.made)
            if (i == x) return n;
        if (x->op == Op::Phi) fatal("internal: a phi of a loop nest without a copy");
        Vec<Inst*> ops;
        for (Inst* o : x->ops) ops.push_back(copy(c, o));
        Inst* n = place(c, h, x, ops);
        c.made.push_back({x, n});
        return n;
    }
    Inst* place(Copies& c, int h, const Inst* x, const Vec<Inst*>& ops) {
        Inst* n = clone_inst(f_, x);
        n->drop_ub_flags();
        for (Inst* o : ops) n->ops.push_back(o);
        return in(c, h).put(n);
    }
    // The value in the k-th lane.
    Inst* lane(Copies& c, Inst* x, int k, Vec<Pair<const Inst*, Inst*>>& made) {
        if (!k || !varies(x)) return copy(c, x);
        for (auto& [i, n] : made)
            if (i == x) return n;
        Inst* n = nullptr;
        for (const Counter& t : counters_)
            if (t.phi == x) n = in(c, home(x)).make(Op::Add, x->ty, {copy(c, x), IRBuilder(f_).entry_const(x->ty, t.step * k)});
        if (!n) {
            Vec<Inst*> ops;
            for (Inst* o : x->ops) ops.push_back(lane(c, o, k, made));
            n = place(c, home(x), x, ops);
        }
        made.push_back({x, n});
        return n;
    }

    // The registers of a value, for a graph that does not compute it.
    const Vec<Inst*>& parts_of(const Given& n) {
        if (n.there) return g_[home(n.x)]->get(n.there, n.node->width);
        if (const Carried* c = carried(n.x)) return n.x == c->phi ? c->parts : c->out;
        return merge(n.x)->parts;
    }
    // What a block's graph starts from: scalars, loads, and registers of other blocks.
    void prepare(int h, Copies& c) {
        NeonGraph& g = *g_[h];
        g.each_scalar([&](VNode* n) { n->scalar = copy(c, n->scalar); });
        IRBuilder b = in(c, h);
        for (const Read& r : reads_) {
            if (r.home != h || r.kind == Read::Same) continue;
            VNode* n = nullptr;
            for (auto& [i, v] : values_[h])
                if (i == r.load) n = v;
            if (!n || !n->users) continue;
            int w = int(ty_size(r.load->mem)), bytes = lanes_ * w;
            Vec<Inst*>& out = n->parts[log2_of(w)];
            if (r.kind == Read::Lanes) {
                out = one_by_one(c, r.load, w, b);
                continue;
            }
            Inst* a = copy(c, r.load->ops[0]);
            Ty t = bytes == 4 ? Ty::F32 : bytes == 8 ? Ty::F64 : Ty::V128;
            for (int k = 0; k < g.registers(w); ++k) {
                Inst* l = b.load(t, t, k ? b.make(Op::Add, Ty::I64, {a, b.entry_const(Ty::I64, 16 * k)}) : a);
                l->tbaa = r.load->tbaa;
                out.push_back(t != Ty::V128 ? b.make(Op::Bitcast, Ty::V128, {l}) : l);
            }
        }
        hand_over(h);
    }
    void hand_over(int h) {
        for (const Given& n : givens_[h])
            if (n.node->users) n.node->parts[log2_of(n.node->width)] = parts_of(n);
    }
    Vec<Inst*> one_by_one(Copies& c, Inst* load, int w, IRBuilder b) {
        Vec<Inst*> words, out;
        for (int k = 0; k < lanes_; ++k) {
            Vec<Pair<const Inst*, Inst*>> made;
            Inst* a = lane(c, load->ops[0], k, made);
            Inst* x = b.load(w == 8 ? Ty::I64 : Ty::I32, load->mem, a);
            x->tbaa = load->tbaa;
            if (w < 8) x = b.make(Op::ZExt, Ty::I64, {x});
            int bit = k * w % 8 * 8;
            if (bit) words.back() = b.make(Op::Or, Ty::I64, {words.back(), b.make(Op::Shl, Ty::I64, {x, b.entry_const(Ty::I64, bit)})});
            else words.push_back(x);
        }
        NeonGraph& g = *g_[home(load)];
        for (Inst*& x : words) x = g.vop(b, ArmForm::FromGpr, Neon::dup[3], {x});
        for (usize k = 0; k < words.size(); k += 2)
            out.push_back(k + 1 < words.size() ? g.vop(b, ArmForm::Binary, Neon::zip1_d, {words[k], words[k + 1]}) : words[k]);
        return out;
    }

    void transform() {
        Block* now[Homes] = {};
        Vec<Inst*> code[Homes], phis[Homes];
        auto blocks = [&](bool vector) {
            Copies c;
            for (int h = 0; h < Homes; ++h) {
                now[h] = at_[h] || h == L ? f_.new_block() : nullptr;
                if (now[h]) now[h]->loop_depth = at_[h] ? at_[h]->loop_depth : 0, now[h]->vector_loop = vector;
                code[h].clear(), phis[h].clear();
                c.to[h] = now[h], c.seq[h] = &code[h];
            }
            return c;
        };
        auto phi = [&](int h, Ty t, InitList<Inst*> from) {
            Inst* p = f_.new_inst(Op::Phi, t);
            for (Inst* o : from) p->ops.push_back(o);
            phis[h].push_back(p);
            return p;
        };
        auto fill = [&](int h) {
            for (Inst* i : phis[h]) now[h]->append(i);
            for (Inst* i : code[h]) now[h]->append(i);
        };
        // The branches of the header, the block before the inner loop, and that loop, between their copies.
        auto connect = [&](Copies& c) {
            Inst *skip = guarded_ ? copy(c, at_[H]->terminator()->ops[0]) : nullptr, *again = copy(c, at_[I]->terminator()->ops[0]);
            auto of = [&](Block* x) { return now[x == at_[P] ? P : x == at_[I] ? I : L]; };
            Block* inner = at_[P] ? now[P] : now[I];
            fill(H);
            IRBuilder(f_, now[H]).end(skip, guarded_ ? of(at_[H]->succs[0]) : inner, guarded_ ? of(at_[H]->succs[1]) : nullptr);
            if (at_[P]) fill(P), IRBuilder(f_, now[P]).end(nullptr, now[I]), now[P]->preds = {now[H]};
            fill(I);
            IRBuilder(f_, now[I]).end(again, of(at_[I]->succs[0]), of(at_[I]->succs[1]));
            now[I]->preds = {at_[P] ? now[P] : now[H], now[I]};
            if (guarded_) now[L]->preds = {now[H], now[I]};
            else now[L]->preds = {now[I]};
        };

        // how many iterations, and what they write
        Block *guard = f_.new_block(), *head = at_[H];
        pre_->succs.replace(head, guard);
        guard->preds = {pre_};
        guard->loop_depth = pre_->loop_depth;
        IRBuilder gb(f_, guard);
        auto k64 = [&](i64 c) { return gb.entry_const(Ty::I64, c); };
        auto wide = [&](Inst* x) { return x->ty == Ty::I64 ? x : gb.make(Op::SExt, Ty::I64, {x}); };
        Inst* from = tested_->phi->ops[pre_idx_];
        Inst* count = gb.make(Op::Sub, Ty::I64, {wide(bound_), wide(from)});
        Inst* ok = gb.make(Op::And, Ty::I32, {gb.make(Op::Slt, Ty::I32, {from, bound_}), gb.make(Op::Sge, Ty::I32, {count, k64(steps_.back())})});
        Copies first; // of addresses in the first iteration
        Vec<Inst*> guard_code;
        for (int h = 0; h < Homes; ++h) first.to[h] = guard, first.seq[h] = &guard_code;
        for (const Counter& c : counters_) first.made.push_back({c.phi, c.phi->ops[pre_idx_]});
        auto placed = [&] { // before what uses it
            for (Inst* i : guard_code) guard->append(i);
            guard_code.clear();
        };
        const i64 size = i64(ty_size(store_->mem));
        Inst* d = copy(first, store_->ops[0]);
        placed();
        Inst* d_end = gb.make(Op::Add, Ty::I64, {d, gb.make(Op::Mul, Ty::I64, {count, k64(size)})});
        auto apart = [&](IRBuilder& b, Inst* p, const Read& r, i64 more) {
            Inst* bytes = r.kind == Read::Row ? b.make(Op::Mul, Ty::I64, {count, b.entry_const(Ty::I64, i64(ty_size(r.load->mem)))})
                                              : b.entry_const(Ty::I64, i64(ty_size(r.load->mem)) + more);
            return b.make(Op::Or, Ty::I32, {b.make(Op::Ule, Ty::I32, {b.make(Op::Add, Ty::I64, {p, bytes}), d}), b.make(Op::Uge, Ty::I32, {p, d_end})});
        };
        bool look = false;
        for (const Read& r : reads_) {
            if (!r.check) continue;
            if (r.home == I || r.home == P) {
                look = true;
                continue;
            }
            u64 most = 0;
            Inst* p = r.load->ops[0];
            if (r.kind == Read::Lanes && small_table(p, &most)) p = p->ops[0];
            p = copy(first, p);
            placed();
            ok = gb.make(Op::And, Ty::I32, {ok, apart(gb, p, r, i64(most))});
        }
        Vec<Inst*> at, ends; // the counters before and after the loop with vectors
        for (const Counter& c : counters_) {
            Inst* n = gb.make(Op::And, Ty::I64, {count, k64(-steps_[0])});
            if (c.phi->ty == Ty::I32) n = gb.make(Op::Trunc, Ty::I32, {n});
            if (c.step != 1) n = gb.make(Op::Mul, c.phi->ty, {n, gb.entry_const(c.phi->ty, c.step)});
            at.push_back(c.phi->ops[pre_idx_]);
            ends.push_back(gb.make(Op::Add, c.phi->ty, {at.back(), n}));
        }
        head->preds.set(pre_idx_, guard);

        // a round of the inner loop that only looks at the addresses
        Block* enter = guard;
        if (look) {
            Copies c = blocks(false);
            for (Block* x : now)
                if (x) x->loop_depth = pre_->loop_depth;
            now[I]->loop_depth = pre_->loop_depth + 1;
            now[I]->vector_loop = true; // it runs once: not worth vectors of its own
            for (const Counter& k : counters_) c.made.push_back({k.phi, k.phi->ops[pre_idx_]});
            Inst* good = gb.entry_const(Ty::I32, 1);
            auto looked = [&](int h, Inst* so_far) {
                IRBuilder b = in(c, h);
                for (const Read& r : reads_)
                    if (r.check && r.home == h) so_far = b.make(Op::And, Ty::I32, {so_far, apart(b, copy(c, r.load->ops[0]), r, 0)});
                return so_far;
            };
            Inst* so_far = phi(I, Ty::I32, {looked(P, good)});
            scalar_phis(c, phi);
            add_operand(so_far, looked(I, so_far));
            close_scalar_phis(c);
            Inst* all = guarded_ ? phi(L, Ty::I32, {good, so_far->ops[1]}) : so_far->ops[1];
            connect(c);
            fill(L);
            gb.end(ok, now[H], head);
            now[H]->preds = {guard};
            enter = now[L], ok = all;
            head->preds.push_back(enter);
            for (const Counter& k : counters_) add_operand(k.phi, k.phi->ops[pre_idx_]);
        }
        // the vector code
        const bool several = steps_.size() > 1;
        auto left = [&](IRBuilder& b, i64 bits) {
            Inst* n = b.make(Op::And, Ty::I64, {count, b.entry_const(Ty::I64, bits)});
            return b.make(Op::Ne, Ty::I32, {n, b.entry_const(Ty::I64, 0)});
        };
        auto outer_block = [&] {
            Block* x = f_.new_block();
            x->loop_depth = pre_->loop_depth;
            return x;
        };
        Block* from_block = enter;
        if (several) {
            from_block = outer_block(), from_block->preds = {enter};
            IRBuilder(f_, enter).end(ok, from_block, head);
        }
        for (usize s = 0; s < steps_.size(); ++s) {
            if (!build(steps_[s])) fatal("internal: a vector step of a loop nest that is no longer one");
            Copies c = blocks(true);
            Block* behind = outer_block();
            if (several) {
                IRBuilder tb(f_, from_block);
                tb.end(s ? left(tb, lanes_) : tb.make(Op::Sge, Ty::I32, {count, tb.entry_const(Ty::I64, lanes_)}), now[H], behind);
                behind->preds = {from_block, now[L]};
            } else {
                IRBuilder(f_, enter).end(ok, now[H], head);
                behind->preds = {now[L]};
            }
            for (int h = 0; h < Homes; ++h)
                if (now[h]) g_[h]->begin(now[h], &code[h], guard);
            Vec<Inst*> counters, next;
            for (usize k = 0; k < counters_.size(); ++k) {
                counters.push_back(s ? at[k] : phi(H, at[k]->ty, {at[k]}));
                c.made.push_back({counters_[k].phi, counters[k]});
            }
            vector_round(c, phi);
            IRBuilder lb = in(c, L);
            Inst* more = nullptr;
            for (usize k = 0; k < counters_.size(); ++k) {
                Inst* n = lb.make(Op::Add, at[k]->ty, {counters[k], lb.entry_const(at[k]->ty, counters_[k].step * lanes_)});
                next.push_back(s ? n : ends[k]);
                if (s) continue;
                add_operand(counters[k], n);
                if (&counters_[k] == tested_) more = lb.make(Op::Ne, Ty::I32, {n, ends[k]});
            }
            connect(c);
            fill(L);
            now[H]->preds = {from_block};
            if (s) IRBuilder(f_, now[L]).end(nullptr, behind);
            else IRBuilder(f_, now[L]).end(more, now[H], behind), now[H]->preds.push_back(now[L]);
            for (usize k = 0; k < counters_.size(); ++k)
                at[k] = several ? IRBuilder(f_, behind).make(Op::Phi, at[k]->ty, {at[k], next[k]}) : next[k];
            from_block = behind;
        }
        IRBuilder mb(f_, from_block);
        mb.end(left(mb, steps_.back() - 1), head, exit_);
        head->preds.push_back(from_block);
        for (usize k = 0; k < counters_.size(); ++k) add_operand(counters_[k].phi, at[k]);
        const usize old = pred_index(exit_, at_[L]);
        exit_->preds.push_back(from_block);
        for (Inst* p : exit_->phis()) add_operand(p, p->ops[old]);
    }
    // One round of the outer loop, with the inner loop in it.
    template <class Phi> void vector_round(Copies& c, Phi& phi) {
        prepare(H, c);
        if (at_[P]) prepare(P, c);
        for (Carried& k : carried_) {
            const Vec<Inst*> start = g_[k.start_home]->get(k.start, size_of(k.phi->ty));
            for (Inst* x : start) k.parts.push_back(phi(I, Ty::V128, {x}));
        }
        scalar_phis(c, phi);
        prepare(I, c);
        for (Carried& k : carried_) {
            const int w = size_of(k.phi->ty);
            if (k.whole) {
                k.out = g_[I]->get(k.whole, w);
                continue;
            }
            k.out = k.parts;
            for (auto& [n, minus] : k.terms) g_[I]->accumulate(k.out, n, w, minus, true);
        }
        hand_over(I); // the sums, for what follows the loop
        for (Carried& k : carried_)
            for (usize r = 0; r < k.parts.size(); ++r) add_operand(k.parts[r], k.out[r]);
        close_scalar_phis(c);
        for (Merge& m : merges_)
            for (usize k = 0; k < m.phi->ops.size(); ++k) { // the header comes first, if control comes from there
                const usize op = guarded_ ? usize(find_pred(k)) : k;
                const Vec<Inst*> x = g_[m.home[op]]->get(m.from[op], size_of(m.phi->ty));
                for (usize r = 0; r < x.size(); ++r) {
                    if (!k) m.parts.push_back(phi(L, Ty::V128, {}));
                    add_operand(m.parts[r], x[r]);
                }
            }
        for (Inst* p : at_[L]->phis())
            if (!varies(p)) {
                Inst* q = phi(L, p->ty, {});
                for (usize k = 0; k < p->ops.size(); ++k) add_operand(q, copy(c, p->ops[guarded_ ? usize(find_pred(k)) : k]));
                c.made.push_back({p, q});
            }
        prepare(L, c);
        IRBuilder lb = in(c, L);
        Inst* to = copy(c, store_->ops[0]);
        const int size = int(ty_size(store_->mem)), bytes = lanes_ * size;
        const Ty t = bytes == 4 ? Ty::F32 : bytes == 8 ? Ty::F64 : Ty::V128;
        const Vec<Inst*> x = g_[L]->get(stored_, size);
        for (usize k = 0; k < x.size(); ++k) {
            Inst* a = k ? lb.make(Op::Add, Ty::I64, {to, lb.entry_const(Ty::I64, i64(16 * k))}) : to;
            lb.store(t, a, t != Ty::V128 ? lb.make(Op::Bitcast, t, {x[k]}) : x[k])->tbaa = store_->tbaa;
        }
    }
    // Which operand of a phi behind the inner loop is the k-th of its copy: there, the header comes first.
    usize find_pred(usize k) const { return pred_index(at_[L], k ? at_[I] : at_[H]); }

    // The inner loop's phis that are the same for every i.
    template <class Phi> void scalar_phis(Copies& c, Phi& phi) {
        Vec<Pair<const Inst*, Inst*>> made;
        for (Inst* p : at_[I]->phis())
            if (!varies(p)) made.push_back({p, phi(I, p->ty, {copy(c, p->ops[1 - self_])})});
        for (auto& p : made) c.made.push_back(p);
    }
    void close_scalar_phis(Copies& c) {
        for (Inst* p : at_[I]->phis())
            if (!varies(p)) {
                Inst* n = copy(c, p->ops[self_]);
                add_operand(copy(c, p), n);
            }
    }
};

// Rows of statements: stores to neighboring elements, and sums of many terms, that compute the same in each lane.
class NeonRows {
   public:
    NeonRows(const Module& m, Function& f) : m_(m), f_(f) {}
    bool run() {
        bool changed = false;
        for (Block* b : f_.blocks) {
            usize stores = 0, adds = 0;
            for (const Inst* i : b->insts) stores += i->op == Op::Store, adds += i->op == Op::Add;
            if (stores < 4 && adds < 7) continue;
            b_ = b;
            while (stores_in_row() || sums()) changed = true;
        }
        return changed;
    }

   private:
    const Module& m_;
    Function& f_;
    Block* b_ = nullptr;
    Optional<AliasInfo> alias_;
    Vec<u32> uses_;
    Vec<i32> pos_;
    Optional<NeonGraph> g_;
    struct Row {
        const Inst* first;
        Vec<Inst*> lanes;
        VNode* node;
    };
    Vec<Row> rows_;
    struct Loads {
        VNode* node;
        Vec<Inst*> lanes;
    };
    Vec<Loads> loads_;
    int computed_ = 0;

    void look() {
        uses_.assign(usize(f_.next_id), 0), pos_.assign(usize(f_.next_id), -1);
        for (const Inst* i : insts_of(f_))
            for (const Inst* o : i->ops) ++uses_[usize(o->id)];
        for (usize k = 0; k < b_->insts.size(); ++k) pos_[usize(b_->insts[k]->id)] = i32(k);
    }
    i32 pos(const Inst* i) const { return pos_[usize(i->id)]; }
    // The object or argument that an address starts from, also if a loop moves it along.
    const Inst* root_of(const Inst* p, Vec<const Inst*>& seen) const {
        auto distance = [](const Inst* x) {
            return x->op == Op::SExt || x->op == Op::ZExt || x->op == Op::Shl || x->op == Op::Mul || x->is_const();
        };
        for (int k = 0; k < 8; ++k) {
            p = base_offset(p, false).base;
            if (p->op != Op::Add || p->ty != Ty::I64) break;
            const Inst *x = p->ops[0], *y = p->ops[1];
            bool moved = contains(seen, x) && y->op == Op::Arg; // p += stride
            if (distance(y) || moved) p = x;
            else if (distance(x)) p = y;
            else return nullptr;
        }
        if (p->op == Op::Arg || p->op == Op::Alloca || p->op == Op::GlobalAddr || p->op == Op::StrAddr) return p;
        if (p->op != Op::Phi || seen.size() > 4) return nullptr;
        if (contains(seen, p)) return p;
        seen.push_back(p);
        const Inst* root = nullptr;
        for (const Inst* o : p->ops) {
            const Inst* r = root_of(o, seen);
            if (!r || (root && r != root && !contains(seen, r))) return nullptr;
            if (!contains(seen, r)) root = r;
        }
        return root;
    }
    bool different(const Inst* x, const Inst* y) const {
        Vec<const Inst*> seen, seen2;
        const Inst *r = root_of(x, seen), *t = root_of(y, seen2);
        if (!r || !t || r == t) return false;
        auto alone = [&](const Inst* p) {
            return p->op == Op::Alloca || (p->op == Op::Arg && usize(p->imm) < f_.restrict_params.size() && f_.restrict_params[usize(p->imm)]);
        };
        return alone(r) || alone(t);
    }
    bool apart(const Inst* x, const Inst* y) {
        if (tbaa_disjoint(x, y)) return true;
        auto p = base_offset(x->ops[0], false), q = base_offset(y->ops[0], false);
        if (p.base == q.base) return p.off + i64(ty_size(x->mem)) <= q.off || q.off + i64(ty_size(y->mem)) <= p.off;
        if (distinct_objects(f_, x->ops[0], y->ops[0])) return true;
        if (different(x->ops[0], y->ops[0])) return true;
        if (!alias_) alias_.emplace(m_, f_);
        return alias_->disjoint(x->ops[0], y->ops[0]);
    }
    // Whether i can move down to the index `to`, past everything but the row.
    bool can_move(const Inst* i, i32 to, const Vec<Inst*>& row) {
        for (i32 k = pos(i) + 1; k < to; ++k) {
            const Inst* x = b_->insts[usize(k)];
            if (x->op == Op::Store ? contains(row, x) : x->op == Op::Load ? i->op == Op::Load : is_pure(x->op) || pure_call(x)) continue;
            if ((x->op != Op::Load && x->op != Op::Store) || !apart(i, x)) return false;
        }
        return true;
    }

    VNode* value(Inst* x) {
        for (usize k = 0; k < rows_.size(); ++k) {
            if (rows_[k].first != x) continue;
            if (rows_[k].node) return rows_[k].node;
            VNode* n = make(Vec<Inst*>(rows_[k].lanes)); // may add rows
            return rows_[k].node = n;
        }
        return nullptr;
    }
    // Notes the operands of a row's instructions as rows. False: the same value stands for two of them.
    bool note(const Vec<Inst*>& lanes) {
        const Inst* a = lanes[0];
        bool may_swap = a->ops.size() == 2 && is_commutative(a->op);
        for (usize k = 0; k < a->ops.size(); ++k) {
            Vec<Inst*> of;
            for (const Inst* i : lanes) {
                bool other = may_swap && i->ops[0]->op != a->ops[0]->op && i->ops[1]->op == a->ops[0]->op;
                of.push_back(i->ops[other ? 1 - k : k]);
            }
            bool known = false;
            for (const Row& r : rows_)
                if (r.first == of[0]) {
                    if (r.lanes != of) return false;
                    known = true;
                }
            if (!known) rows_.push_back({of[0], of, nullptr});
        }
        return true;
    }
    VNode* make(const Vec<Inst*>& lanes) {
        Inst* a = lanes[0];
        if (!is_int_ty(a->ty) || rows_.size() > 64) return nullptr;
        auto every = [&](auto&& is) {
            for (Inst* i : lanes)
                if (!is(i)) return false;
            return true;
        };
        if (every([&](const Inst* i) { return i->is_const() && i->ty == a->ty; })) {
            if (every([&](const Inst* i) { return i->imm == a->imm; })) return g_->splat(a);
            VNode* n = g_->node(VKind::Table, a->ty);
            n->lo = INT64_MAX, n->hi = INT64_MIN;
            for (const Inst* i : lanes) {
                i64 v = const_imm(i->ty, i->imm);
                n->table.push_back(v), n->lo = min(n->lo, v), n->hi = max(n->hi, v);
            }
            return n;
        }
        if (every([&](const Inst* i) { return i == a; })) return g_->splat(a);
        if (!every([&](const Inst* i) {
                return i->op == a->op && i->ty == a->ty && i->block == b_ && i->ops.size() == a->ops.size()
                    && (i->op == Op::Load ? i->mem == a->mem && i->mem_signed == a->mem_signed : is_pure(i->op) && i->imm == a->imm)
                    && i->op != Op::Phi;
            }))
            return nullptr;
        if (a->op == Op::Load) {
            if (!is_int_ty(a->mem) || lanes.size() * ty_size(a->mem) > 64) return nullptr;
            auto at = base_offset(a->ops[0], false);
            for (usize k = 1; k < lanes.size(); ++k) {
                auto x = base_offset(lanes[k]->ops[0], false);
                if (x.base != at.base || x.off != at.off + i64(k * ty_size(a->mem))) return nullptr;
            }
            VNode* n = g_->node(VKind::Load, a->ty);
            Interval r = loaded(a);
            n->scalar = a, n->lo = r.lo, n->hi = r.hi;
            loads_.push_back({n, lanes});
            return n;
        }
        if (!note(lanes)) return nullptr;
        if (a->op == Op::Select) {
            for (const Inst* i : lanes)
                if (is_compare(i->ops[0]->op) != is_compare(a->ops[0]->op)) return nullptr;
            if (is_compare(a->ops[0]->op)) {
                Vec<Inst*> tests;
                for (const Inst* i : lanes) tests.push_back(i->ops[0]);
                if (!note(tests)) return nullptr;
            }
            Extreme e = extreme_of(a->ops[0], a->ops[1], a->ops[2]);
            for (const Inst* i : lanes) {
                Extreme x = extreme_of(i->ops[0], i->ops[1], i->ops[2]);
                if (x.kind != e.kind || x.uns != e.uns || (e.x && (x.x == i->ops[0]->ops[0]) != (e.x == a->ops[0]->ops[0]))) return nullptr;
            }
        }
        ++computed_;
        return node_for(*g_, a, [&](Inst* o) { return value(o); });
    }
    void start(int lanes) {
        g_.emplace(f_, lanes);
        rows_.clear(), loads_.clear();
        computed_ = 0;
    }
    // How many instructions are gone when nothing uses `gone` any more.
    int saved(Vec<Inst*> gone) const {
        int n = 0;
        Vec<Pair<const Inst*, u32>> used;
        while (!gone.empty()) {
            Inst* x = gone.back();
            gone.pop_back();
            n += x->op != Op::Const && x->op != Op::Phi;
            for (Inst* o : x->ops) {
                if (o->block != b_ || o->op == Op::Phi || (o->op != Op::Load && !is_pure(o->op))) continue;
                u32 seen = 0;
                for (auto& [i, k] : used)
                    if (i == o) seen = ++k;
                if (!seen) used.push_back({o, 1}), seen = 1;
                if (seen == uses_[usize(o->id)]) gone.push_back(o);
            }
        }
        return n;
    }
    bool loads_can_move(i32 to, const Vec<Inst*>& row) {
        for (const Loads& l : loads_)
            for (const Inst* i : l.lanes)
                if (l.node->users && !can_move(i, to, row)) return false;
        return true;
    }
    void emit_loads(IRBuilder b) {
        for (const Loads& l : loads_) {
            if (!l.node->users) continue;
            int w = int(ty_size(l.lanes[0]->mem)), bytes = g_->lanes() * w;
            Vec<Inst*>& out = l.node->parts[log2_of(w)];
            for (int k = 0; k < g_->registers(w); ++k) {
                Ty t = bytes >= 16 ? Ty::V128 : bytes == 8 ? Ty::F64 : Ty::I32;
                Inst* x = b.load(t, t, b.offset(l.lanes[0]->ops[0], 16 * k));
                x->tbaa = l.lanes[0]->tbaa;
                out.push_back(bytes >= 16      ? x
                                  : bytes == 8 ? b.make(Op::Bitcast, Ty::V128, {x})
                                               : g_->vop(b, ArmForm::FromGpr, Neon::dup[2], {x}));
            }
        }
    }

    bool stores_in_row() {
        look();
        struct Place {
            Inst* i;
            const Inst* base;
            i64 off;
        };
        Vec<Place> all;
        for (Inst* i : b_->insts)
            if (i->op == Op::Store && is_int_ty(i->mem) && i->mem != Ty::I64 && is_int_ty(i->ops[1]->ty) && !i->ops[1]->is_const()) {
                auto p = base_offset(i->ops[0], false);
                all.push_back({i, p.base, p.off});
            }
        if (all.size() < 4 || all.size() > 512) return false;
        stable_sort(all, [](const Place& x, const Place& y) { return x.base != y.base ? x.base->id < y.base->id : x.off < y.off; });
        for (usize k = 0; k + 4 <= all.size(); ++k) {
            i64 size = i64(ty_size(all[k].i->mem));
            usize n = 1;
            while (k + n < all.size() && i64(n) * size < 16 && all[k + n].base == all[k].base && all[k + n].i->mem == all[k].i->mem
                   && all[k + n].off == all[k].off + i64(n) * size)
                ++n;
            for (usize lanes = std::bit_floor(n); lanes >= 4; lanes /= 2) {
                Vec<Inst*> row;
                for (usize j = 0; j < lanes; ++j) row.push_back(all[k + j].i);
                if (store_row(row)) return true;
            }
        }
        return false;
    }
    bool store_row(const Vec<Inst*>& row) {
        start(int(row.size()));
        Vec<Inst*> what;
        i32 last = 0;
        for (Inst* s : row) what.push_back(s->ops[1]), last = max(last, pos(s));
        VNode* n = g_->number(make(what));
        int w = int(ty_size(row[0]->mem)), bytes = g_->lanes() * w;
        if (!n || !computed_) return false;
        g_->use(n, 8 * w);
        if (!g_->choose_widths() || (g_->cost() + 1) * 2 > saved(row)) return false;
        for (const Inst* s : row)
            if (!can_move(s, last, row)) return false;
        if (!loads_can_move(last, row)) return false;
        Vec<Inst*> seq;
        g_->begin(b_, &seq, nullptr);
        IRBuilder b = g_->ib();
        emit_loads(b);
        Inst* v = g_->get(n, w)[0];
        if (bytes == 8) v = b.make(Op::Bitcast, Ty::F64, {v});
        else if (bytes == 4) v = g_->to_scalar(b, v, 4);
        b.store(v->ty, row[0]->ops[0], v)->tbaa = row[0]->tbaa;
        replace(seq, usize(last), row);
        return true;
    }
    // Puts code before an index, and takes the row's stores away.
    void replace(const Vec<Inst*>& seq, usize at, const Vec<Inst*>& row) {
        Vec<Inst*> old = std::move(b_->insts);
        b_->insts.clear();
        for (usize k = 0; k < old.size(); ++k) {
            if (k == at)
                for (Inst* x : seq) b_->append(x);
            if (!contains(row, old[k])) b_->append(old[k]);
        }
        alias_.reset();
        eliminate_dead_code(f_);
    }

    void leaves_of(Inst* x, Op op, Vec<Inst*>& out) const {
        for (Inst* o : x->ops) {
            if (o->op == op && o->ty == x->ty && o->block == b_ && uses_[usize(o->id)] == 1 && out.size() < 80) leaves_of(o, op, out);
            else out.push_back(o);
        }
    }
    bool sums() {
        look();
        for (usize k = b_->insts.size(); k-- > 0;) {
            Inst* root = b_->insts[k];
            if (root->op != Op::Add || root->ty != Ty::I32) continue;
            if (uses_[usize(root->id)] == 1 && k + 1 < b_->insts.size()
                && any_of(b_->insts, [&](const Inst* u) { return u->op == Op::Add && u->ty == Ty::I32 && contains(u->ops, root); }))
                continue; // part of a longer sum
            Vec<Inst*> leaves;
            leaves_of(root, Op::Add, leaves);
            if (leaves.size() < 8) continue;
            for (usize from = 0; from + 8 <= leaves.size(); ++from)
                for (usize lanes = 16; lanes >= 8; lanes /= 2)
                    if (from + lanes <= leaves.size() && sum_row(root, k, leaves, from, lanes)) return true;
        }
        return false;
    }
    bool sum_row(Inst* root, usize at, const Vec<Inst*>& leaves, usize from, usize lanes) {
        Vec<Inst*> row(leaves.begin() + isize(from), leaves.begin() + isize(from + lanes));
        for (const Inst* i : row)
            if (i->op != row[0]->op || i->block != b_ || i->op == Op::Phi || uses_[usize(i->id)] != 1) return false;
        start(int(lanes));
        VNode* n = g_->number(make(row));
        if (!n || loads_.empty()) return false;
        g_->use(n);
        if (!g_->choose_widths() || !n->width || (g_->cost() + 3) * 2 > saved(row) + int(lanes) - 1 || !loads_can_move(i32(at), {}))
            return false;
        Vec<Inst*> seq;
        g_->begin(b_, &seq, nullptr);
        IRBuilder b = g_->ib();
        emit_loads(b);
        Inst* sum = nullptr;
        int w = n->width;
        if (w <= 2 && int(lanes) * w <= 16) {
            u32 insn = g_->sized(n->lo < 0 ? 0x0E303800 : 0x2E303800, w) | (int(lanes) * w == 16 ? Neon::high : 0); // saddlv, uaddlv
            sum = g_->to_scalar(b, g_->vop(insn, g_->get(n, w)[0]), 4, w == 2 ? Neon::umov_s0 : n->lo < 0 ? 0x0E022C00 : 0x0E023C00);
        } else {
            Vec<Inst*> acc(usize(g_->registers(4)), g_->constants({}, 0, 4));
            const Inst* none = acc[0];
            g_->accumulate(acc, n, 4, false);
            Inst* all = nullptr;
            for (Inst* x : acc)
                if (x != none) all = all ? g_->vop(g_->sized(Neon::add, 4), all, x) : x;
            sum = g_->to_scalar(b, g_->vop(g_->sized(Neon::addv, 4), all), 4);
        }
        for (usize k = 0; k < leaves.size(); ++k)
            if (k < from || k >= from + lanes) sum = b.make(Op::Add, Ty::I32, {sum, leaves[k]});
        for (Inst* i : insts_of(f_))
            for (usize k = 0; k < i->ops.size(); ++k)
                if (i->ops[k] == root) set_operand(i, k, sum);
        replace(seq, at + 1, {});
        return true;
    }
};

}

bool vectorize_rows_neon(const Module& m, Function& f) { return NeonRows(m, f).run(); }
bool vectorize_loops_neon(Function& f) {
    const bool nests = NeonNests(f).run();
    return NeonLoops(f).run() || nests;
}

}
