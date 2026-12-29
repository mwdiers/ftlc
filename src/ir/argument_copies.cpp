// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#include "ir/builder.h"
#include "ir/cfg.h"
#include "ir/passes.h"
#include "ir/util.h"

namespace Ftl::IR {

// Copies functions for the calls that pass constants which decide branches in the function's loops:
//     float cost(const float* in, float* out, int n) { for (..) { ..; if (out) out[i] = ..; } }
// called with out = 0 in one place and with an address in another. The copy has the constants in place of its parameters.
// A function that only passes such a parameter on (a dispatcher for calls through a table of functions) is copied too, if
// one of its callees is. propagate_constant_arguments handles what all calls agree on, and runs before.
namespace {
constexpr u32 copied_size_limit = 1000; // IR instructions of the function
constexpr u32 inlined_size_limit = 4000;
constexpr usize copies_per_function = 2;
constexpr u32 deciding_tests = 2; // fewer in a loop are left to unswitch_loops
constexpr int copy_depth = 4;

struct ArgumentCopies {
    Module& m;
    struct Info {
        bool usable = false;
        u64 passed = 0;             // parameters given to other functions as they are
        u64 decides = 0;            // parameters that decide a branch in a loop, here or in a callee
        SmallVec<u64, 4> tests;     // for each such branch here: the parameters it needs
        usize copies = 0;
    };
    struct Known {
        u64 mask = 0;
        Vec<i64> v;
        bool operator==(const Known&) const = default;
    };
    struct Copy {
        Function* of;
        Known known;
        Function* f; // null: not worth it
    };
    UnorderedMap<const Function*, u32> pos;
    Vec<Info> info;
    Vec<Copy> made;
    Vec<Function*> added;
    u64 room = 0;

    explicit ArgumentCopies(Module& mod) : m(mod), info(mod.funcs.size()) {}

    bool usable(const Function& f) const {
        return !f.is_runtime && &f != m.main && !f.blocks.empty() && !f.params.empty() && !f.profiled && !f.naked_asm
            && !f.undefined && !f.calls_setjmp && !f.code && !f.memo && f.allocator <= 0 && f.fnptr_table.empty()
            && !f.fnptr_thunk && f.local_consts.empty() && !(f.attrs & (FnAttr::NoInline | FnAttr::Cold | FnAttr::Naked))
            && !has_musttail(f);
    }
    static u64 bit(const Inst* arg) { return arg->imm >= 0 && arg->imm < 64 ? u64{1} << arg->imm : 0; }
    static bool constant(const Function& g, const Inst* call, usize a) {
        const Inst* o = a < call->ops.size() ? call->ops[a] : nullptr;
        return a < 64 && a < g.params.size() && o && o->is_const() && (o->ty == Ty::I32 || o->ty == Ty::I64) && o->ty == g.params[a];
    }

    static bool slow_call(const Inst* i) {
        return !i->block->cold && !i->block->hint_cold && !never_returns(i->callee) && !(i->callee->attrs & FnAttr::Cold);
    }

    static void find_loops(Function& f) {
        compute_rpo(f), compute_dominators(f), compute_loop_depth(f);
        list_calls(f); // in the new order of the blocks
    }

    void scan(Function& f, Info& x) {
        find_loops(f);
        InstMap<u64> from(f, 0);
        InstMap<u8> pure(f, 0);
        for (Block* b : f.blocks)
            for (Inst* i : b->insts) {
                if (i->op == Op::Arg) {
                    from[i] = bit(i), pure[i] = from[i] != 0;
                } else if (i->op == Op::Const) {
                    pure[i] = 1;
                } else if (is_int_compare(i->op) || is_int_alu(i->op) || i->op == Op::SExt || i->op == Op::ZExt || i->op == Op::Trunc) {
                    bool all = true;
                    u64 mask = 0;
                    for (const Inst* o : i->ops) all &= pure[o] || o->op == Op::Const, mask |= from[o];
                    if (all) pure[i] = 1, from[i] = mask;
                } else if ((i->op == Op::CondBr || i->op == Op::Switch) && b->loop_depth > 0 && pure[i->ops[0]] && from[i->ops[0]]) {
                    x.tests.push_back(from[i->ops[0]]);
                    x.decides |= from[i->ops[0]];
                } else if (i->op == Op::Call) {
                    for (const Inst* o : i->ops)
                        if (o->op == Op::Arg) x.passed |= bit(o);
                }
            }
    }

    Known known_at(const Inst* call, const Info& x) const {
        Known k;
        for (usize a = 0; a < call->ops.size() && a < 64; ++a)
            if ((x.decides >> a & 1) && constant(*call->callee, call, a)) k.mask |= u64{1} << a, k.v.push_back(call->ops[a]->imm);
        return k;
    }

    Function* copy_body(const Function& g, const Known& k, usize n) {
        Function* c = arena().make<Function>(g);
        c->name = g.name + ".args" + std::to_string(n);
        c->attrs = u16((g.attrs | FnAttr::Internal) & ~FnAttr::Weak);
        c->blocks.clear(), c->dom_kids.clear(), c->block_freq.clear(), c->calls.clear(), c->cross_users.clear();
        c->lowered_callees.clear();
        c->global_uses = {};
        c->rpo_epoch = c->dom_epoch = c->loop_epoch = c->reach_epoch = c->reach_cuts = c->numbered_tree = ~0u;
        c->next_id = 0;
#ifdef FTL_CHECKED
        c->inst_stamps.clear(), c->inst_hashes.clear(), c->op_hashes.clear(), c->edits_checked_ids = 0;
#endif
        c->lines.clear();
        InstMap<Inst*> vmap(g, nullptr);
        BlockMap<Block*> bmap(g, nullptr);
        for (usize b = 0; b < g.blocks.size(); ++b) {
            const Block* from = g.blocks[b];
            Block* to = bmap[b] = c->new_block();
            to->cold = from->cold, to->hint_cold = from->hint_cold, to->dispatch = from->dispatch;
            to->in_handler = from->in_handler, to->count = from->count;
        }
        UnorderedMap<const Block*, Block*> at;
        for (usize b = 0; b < g.blocks.size(); ++b) at.emplace(g.blocks[b], bmap[b]);
        for (usize b = 0; b < g.blocks.size(); ++b) {
            for (Block* s : g.blocks[b]->succs) bmap[b]->succs.push_back(at[s]);
            for (Block* p : g.blocks[b]->preds) bmap[b]->preds.push_back(at[p]);
            for (const Inst* i : g.blocks[b]->insts) {
                Inst* ni = clone_inst(*c, i);
                ni->ops = i->ops;
                vmap[i] = ni;
                if (usize(i->id) < g.lines.size() && g.lines[i->id]) {
                    if (usize(ni->id) >= c->lines.size()) c->lines.resize(usize(ni->id) + 1, 0);
                    c->lines[ni->id] = g.lines[i->id];
                }
                bmap[b]->append(ni);
            }
        }
        for (DebugVar& v : c->debug_vars)
            if (v.slot) v.slot = vmap[v.slot];
        IRBuilder ib(*c);
        Inst* consts[64] = {};
        usize at_v = 0;
        for (usize a = 0; a < 64; ++a)
            if (k.mask >> a & 1) consts[a] = ib.entry_const(g.params[a], k.v[at_v++]);
        for (Block* b : c->blocks)
            for (Inst* i : b->insts) {
                if (i->op == Op::Const) continue;
                edit_ops(i, [&](OpList& ops) {
                    for (Inst*& o : ops)
                        o = o->op == Op::Arg && bit(o) && consts[o->imm] && o->ty == g.params[o->imm] ? consts[o->imm] : vmap[o];
                });
            }
        return c;
    }

    // Next to a call in the loop, a test costs nothing.
    static bool loops_without_calls(Function& f) {
        find_loops(f);
        bool loops = false;
        for (const Block* b : f.blocks) {
            if (b->loop_depth == 0) continue;
            loops = true;
            if (any_of(b->insts, [](const Inst* i) { return i->op == Op::Call && slow_call(i); })) return false;
        }
        return loops;
    }

    // The copies are called from few places: those with one call go into their caller if it has no loop of its own.
    void inline_copies() {
        UnorderedMap<const Function*, u32> calls;
        for (const Function* c : added) calls.emplace(c, 0);
        auto count = [&](const Function& f) {
            for (const Inst* i : f.calls)
                if (auto c = calls.find(i->callee); c != calls.end()) ++c->second;
        };
        for (const Function* f : m.funcs) count(*f);
        for (const Function* f : added) count(*f);
        auto into = [&](Function& f) {
            Vec<Inst*> now;
            for (Inst* i : f.calls)
                if (auto c = calls.find(i->callee); c != calls.end() && c->second == 1 && !i->block->cold) now.push_back(i);
            if (now.empty()) return;
            find_loops(f);
            if (any_of(f.blocks, [](const Block* b) { return b->loop_depth > 0; })) return;
            u32 size = code_size(f);
            erase_if(now, [&](const Inst* i) { return i->callee == &f || (size += code_size(*i->callee)) > inlined_size_limit; });
            if (now.empty()) return;
            inline_call_sites(f, now);
            cleanup_function(m, f);
            list_calls(f);
        };
        for (Function* f : added) into(*f);
        for (Function* f : m.funcs)
            if (any_of(f->calls, [&](const Inst* i) { return calls.contains(i->callee); })) into(*f);
    }

    // The copy of the call's callee for its constants, made if it pays.
    Function* copy_for(const Inst* call, int depth) {
        Function& g = *call->callee;
        auto p = pos.find(&g);
        if (p == pos.end() || call->ops.size() < g.params.size() || call->musttail) return nullptr;
        Info& x = info[p->second];
        if (!x.usable || !x.decides) return nullptr;
        Known k = known_at(call, x);
        if (!k.mask) return nullptr;
        for (const Copy& c : made)
            if (c.of == &g && c.known == k) return c.f;
        if (depth > copy_depth || x.copies >= copies_per_function) return nullptr;
        u32 decided = 0;
        for (u64 t : x.tests) decided += (t & ~k.mask) == 0;
        if (decided < deciding_tests && !(x.passed & k.mask)) return nullptr;
        u32 size = code_size(g);
        if (size > copied_size_limit) return nullptr;
        Function* c = copy_body(g, k, x.copies + 1);
        cleanup_function(m, *c);
        list_calls(*c);
        usize slot = made.size();
        made.push_back({&g, k, nullptr});
        ++x.copies;
        u32 now = code_size(*c);
        bool pays = decided >= deciding_tests && now < size && loops_without_calls(*c);
        if (pays && now > room) pays = false;
        u64 before = room;
        room -= min<u64>(room, now);
        if (retarget(*c, depth + 1) || pays) {
            made[slot].f = c;
            added.push_back(c);
            return c;
        }
        room = before;
        --x.copies;
        release_body(*c);
        return nullptr;
    }

    bool retarget(Function& f, int depth) {
        bool any = false;
        for (Inst* i : f.calls) {
            if (!i->callee || i->block->cold) continue;
            if (Function* c = copy_for(i, depth)) i->callee = c, touch(i), any = true;
        }
        return any;
    }

    void run() {
        usize n = m.funcs.size();
        UnorderedSet<const Function*> from_asm;
        if (m.asm_fixes)
            for (const auto& [f, fixes] : *m.asm_fixes) from_asm.insert(f);
        pos.reserve(n);
        u64 total = 0;
        for (usize k = 0; k < n; ++k) {
            const Function& f = *m.funcs[k];
            total += u64(f.next_id);
            if (usable(f) && !from_asm.contains(&f)) info[k].usable = true, pos.emplace(&f, u32(k));
        }
        room = max<u64>(total / 50, 2000);
        Vec<Function*> work;
        Vec<u8> wanted(n, 0);
        auto want = [&](const Function* g) {
            auto p = pos.find(g);
            if (p == pos.end() || wanted[p->second]) return;
            wanted[p->second] = 1, work.push_back(m.funcs[p->second]);
        };
        for (const Function* f : m.funcs)
            for (const Inst* i : f->calls)
                if (i->callee && !i->callee->is_runtime)
                    for (usize a = 0; a < i->ops.size(); ++a)
                        if (constant(*i->callee, i, a)) {
                            want(i->callee);
                            break;
                        }
        Vec<Function*> all;
        while (!work.empty()) {
            Vec<Function*> now = std::move(work);
            work = {};
            for_each_function(m, now, [&](Function& f) { scan(f, info[pos.find(&f)->second]); });
            for (Function* f : now) {
                all.push_back(f);
                if (!info[pos.find(f)->second].passed) continue;
                for (const Inst* i : f->calls)
                    if (i->callee && any_of(i->ops, [](const Inst* o) { return o->op == Op::Arg; })) want(i->callee);
            }
        }
        for (bool again = true; again;) {
            again = false;
            for (const Function* f : all) {
                Info& x = info[pos.find(f)->second];
                if (!x.passed) continue;
                for (const Inst* i : f->calls) {
                    auto p = pos.find(i->callee);
                    if (p == pos.end() || i->block->cold) continue;
                    u64 to = info[p->second].decides;
                    for (usize a = 0; to && a < i->ops.size() && a < 64; ++a)
                        if ((to >> a & 1) && i->ops[a]->op == Op::Arg && (bit(i->ops[a]) & ~x.decides))
                            x.decides |= bit(i->ops[a]), again = true;
                }
            }
        }
        if (none_of(info, [](const Info& x) { return x.decides != 0; })) return;
        bool any = false;
        for (usize k = 0; k < n; ++k) any |= retarget(*m.funcs[k], 0);
        if (!any) return;
        inline_copies();
        m.funcs.insert(m.funcs.end(), added.begin(), added.end());
        Vec<Vec<Function*>> callees(m.funcs.size());
        for (usize k = 0; k < m.funcs.size(); ++k)
            for (const Inst* i : m.funcs[k]->calls) callees[k].push_back(i->callee);
        drop_uncalled_functions(m, callees);
    }
};
}

void copy_for_constant_arguments(Module& m) {
    if (m.main && !m.optimize_size && !m.profiled) ArgumentCopies(m).run();
}

}
