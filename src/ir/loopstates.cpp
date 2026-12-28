// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#include "ir/builder.h"
#include "ir/cfg.h"
#include "ir/passes.h"
#include "ir/util.h"

// A loop often carries a flag or a state from one round to the next that only ever holds constants, and tests it in
// every round. Here such a loop gets a copy of its blocks for each value the flag can have there, so the tests go away
// and a run of rounds in the same state becomes a loop of its own. A block is copied only if a later test, in this
// round or the next, depends on the value: everything else stays shared.

namespace Ftl::IR {

namespace {

constexpr usize max_state_loop_insts = 3000;
constexpr usize max_state_growth = 200;
constexpr usize max_state_function_growth = 400;
constexpr usize max_state_phis = 64, max_state_values = 16, max_state_nodes = 512;
constexpr int max_state_loops = 4;
constexpr u8 no_value = 0xff;

struct LoopStates {
    // One copy of a block: the values of the state phis that matter from here on, and the loop-invariant conditions
    // that were tested on every way here.
    struct Node {
        Block* b;
        SmallVec<u8, 8> vals;
        u64 known = 0, truth = 0;
        Vec<Pair<u32, i32>> out; // successor of b, node (-1: leaves the loop)
        bool queued = false;
        Block* to = nullptr;
        Vec<Inst*> made;
    };
    struct Original {
        Vec<Inst*> insts;
        BlockList preds, succs;
    };

    Function& f;
    Vec<u8> in;
    Vec<Block*> body, latches, outside;
    Vec<Inst*> web;       // the state phis
    Vec<i32> web_of;      // by instruction: its place in web, or -1
    Vec<i64> values;      // the constants they can have
    Vec<u64> uses, live;  // by block: state phis its branch tests, and those that matter after its phis
    Vec<Inst*> conds;     // loop-invariant conditions
    Vec<Node> nodes;
    Vec<Vec<i32>> nodes_of;
    Vec<i32> work;
    usize body_size = 0, node_size = 0, limit = 0, growth = 0;

    explicit LoopStates(Function& fn) : f(fn) {}

    [[nodiscard]] bool inside(const Block* b) const { return usize(b->id) < in.size() && in[b->id]; }
    [[nodiscard]] i32 state_of(const Inst* i) const { return usize(i->id) < web_of.size() ? web_of[i->id] : -1; }
    u8 value_index(i64 v) {
        for (usize k = 0; k < values.size(); ++k)
            if (values[k] == v) return u8(k);
        values.push_back(v);
        return u8(values.size() - 1);
    }

    bool collect_web(const Block* h) {
        web.clear(), values.clear();
        web_of.assign(usize(f.next_id), -1);
        for (Inst* p : h->phis()) {
            if ((p->ty != Ty::I32 && p->ty != Ty::I64) || state_of(p) >= 0) continue;
            usize first = web.size(), first_value = values.size();
            auto add = [&](Inst* i) { web_of[i->id] = i32(web.size()), web.push_back(i); };
            add(p);
            bool ok = true, merges = false;
            for (usize w = first; ok && w < web.size(); ++w) {
                Inst* q = web[w];
                ok = web.size() <= max_state_phis;
                for (usize k = 0; q->block == h && k < h->preds.size(); ++k)
                    ok &= inside(h->preds[k]) || q->ops[k]->is_const();
                for (Inst* o : q->ops) {
                    if (o->is_const()) value_index(o->imm), merges |= q != p;
                    else if (o->op != Op::Phi || !o->block || !inside(o->block) || o->ty != p->ty) ok = false;
                    else if (state_of(o) < 0) add(o);
                    if (!ok) break;
                }
                if (q == p && ok)
                    for (usize k = 0; k < h->preds.size(); ++k) merges |= inside(h->preds[k]) && q->ops[k]->is_const();
            }
            if (ok && merges && values.size() <= max_state_values) continue;
            for (usize w = first; w < web.size(); ++w) web_of[web[w]->id] = -1;
            web.resize(first), values.resize(first_value);
        }
        return !web.empty() && values.size() >= 2;
    }

    u64 tested(const Inst* v, int depth = 4) const {
        if (i32 s = state_of(v); s >= 0) return u64{1} << s;
        if (depth == 0 || v->ops.empty() || v->ops.size() > 2 || !decision_op(v->op) || v->op == Op::Select) return 0;
        u64 m = 0;
        for (const Inst* o : v->ops) {
            if (o->is_const()) continue;
            u64 x = tested(o, depth - 1);
            if (!x) return 0;
            m |= x;
        }
        return m;
    }
    bool eval(const Inst* v, const Node& n, i64& out) const {
        if (v->is_const()) return out = v->imm, true;
        if (i32 s = state_of(v); s >= 0) return n.vals[s] != no_value && (out = const_imm(v->ty, values[n.vals[s]]), true);
        i64 x, y;
        if (!eval(v->ops[0], n, x)) return false;
        if (v->ops.size() == 1) {
            if (v->op == Op::Trunc) out = i64(i32(x));
            else if (v->op == Op::SExt) out = v->ops[0]->ty == Ty::I32 ? i64(i32(x)) : x;
            else out = fold_int_unary(v->op, x);
        } else if (!eval(v->ops[1], n, y) || !fold_int_binary(v->op, x, y, v->ops[0]->ty == Ty::I64, out)) {
            return false;
        }
        out = const_imm(v->ty, out);
        return true;
    }

    u64 live_on_edge(const Block* b, const Block* s) const {
        u64 m = live[s->id];
        if (!m) return 0;
        usize k = SIZE_MAX;
        for (const Inst* p : s->phis()) {
            i32 w = state_of(p);
            if (w < 0 || !(m >> w & 1)) continue;
            m &= ~(u64{1} << w);
        }
        for (const Inst* p : s->phis()) {
            i32 w = state_of(p);
            if (w < 0 || !(live[s->id] >> w & 1)) continue;
            if (k == SIZE_MAX) k = pred_index(s, b);
            if (i32 o = state_of(p->ops[k]); o >= 0) m |= u64{1} << o;
        }
        return m;
    }
    bool find_tests() {
        uses.assign(f.blocks.size(), 0), live.assign(f.blocks.size(), 0);
        bool any = false;
        for (const Block* b : body) {
            const Inst* t = b->terminator();
            if (t->op == Op::CondBr || t->op == Op::Switch) uses[b->id] = tested(t->ops[0]);
            any |= uses[b->id] != 0;
        }
        for (bool changed = any; changed;) {
            changed = false;
            for (usize k = body.size(); k-- > 0;) {
                const Block* b = body[k];
                u64 m = uses[b->id];
                for (const Block* s : b->succs)
                    if (inside(s)) m |= live_on_edge(b, s);
                if (m != live[b->id]) live[b->id] = m, changed = true;
            }
        }
        return any;
    }

    [[nodiscard]] bool invariant(const Inst* v, int depth = 4) const {
        if (!v->block || !inside(v->block) || v->is_const()) return true;
        if (depth == 0 || v->ops.empty() || !decision_op(v->op)) return false;
        return std::ranges::all_of(v->ops, [&](const Inst* o) { return invariant(o, depth - 1); });
    }

    i32 node_for(Block* s, const SmallVec<u8, 8>& vals, u64 known, u64 truth) {
        for (i32 k : nodes_of[s->id]) {
            Node& n = nodes[k];
            if (!std::equal(vals.begin(), vals.end(), n.vals.begin(), n.vals.end())) continue;
            u64 both = known & n.known & ~(truth ^ n.truth);
            if (both != n.known) {
                n.known = both, n.truth &= both;
                if (!n.queued) n.queued = true, work.push_back(k);
            }
            return k;
        }
        i32 k = i32(nodes.size());
        Node& n = nodes.emplace_back();
        n.b = s, n.vals = vals, n.known = known, n.truth = truth & known, n.queued = true;
        nodes_of[s->id].push_back(k);
        node_size += s->insts.size();
        work.push_back(k);
        return k;
    }
    template <class Value>
    i32 enter(Block* s, usize pred, u64 known, u64 truth, Value value) {
        SmallVec<u8, 8> vals;
        vals.resize(web.size(), no_value);
        for (usize w = 0; w < web.size(); ++w)
            if (live[s->id] >> w & 1) vals[w] = value(web[w]->block == s ? web[w]->ops[pred] : web[w]);
        return node_for(s, vals, known, truth);
    }
    void visit(i32 at) {
        Block* b = nodes[at].b;
        const Inst* t = b->terminator();
        i32 only = -1;
        i32 cond = -1;
        if (b->succs.size() > 1) {
            i64 c;
            if (uses[b->id] && eval(t->ops[0], nodes[at], c)) {
                only = t->op == Op::Switch ? i32(switch_succ(f, t, c)) : c ? 0 : 1;
            } else if (t->op == Op::CondBr) {
                for (usize k = 0; k < conds.size() && cond < 0; ++k)
                    if (conds[k] == t->ops[0]) cond = i32(k);
                if (cond >= 0 && nodes[at].known >> cond & 1) only = nodes[at].truth >> cond & 1 ? 0 : 1;
            }
        }
        nodes[at].out.clear();
        for (u32 k = 0; k < b->succs.size(); ++k) {
            if (only >= 0 && k != u32(only)) continue;
            Block* s = b->succs[k];
            i32 to = -1;
            if (inside(s)) {
                u64 known = nodes[at].known, truth = nodes[at].truth;
                if (cond >= 0) known |= u64{1} << cond, truth = k == 0 ? truth | u64{1} << cond : truth & ~(u64{1} << cond);
                SmallVec<u8, 8> from = nodes[at].vals;
                to = enter(s, pred_index(s, b), known, truth, [&](const Inst* o) {
                    return o->is_const() ? value_index(o->imm) : from[state_of(o)];
                });
            }
            nodes[at].out.push_back({k, to});
        }
    }

    // Every round has to come back to each state, or a copy would only peel off some rounds, and the copies must not
    // form a loop with two entries.
    bool worthwhile(const Block* h, const Vec<i32>& entries) {
        if (nodes_of[h->id].size() < 2) return false;
        usize n = nodes.size();
        Vec<Vec<i32>> preds(n);
        Vec<u8> state(n, 0);
        Vec<i32> post, idom(n, -2), num(n, -1);
        Vec<Pair<i32, usize>> stack;
        for (i32 e : entries) {
            if (state[e]) continue;
            state[e] = 1, stack.push_back({e, 0});
            while (!stack.empty()) {
                auto& [x, k] = stack.back();
                if (k == nodes[x].out.size()) {
                    num[x] = i32(post.size()), post.push_back(x), stack.pop_back();
                    continue;
                }
                i32 y = nodes[x].out[k++].second;
                if (y >= 0 && !state[y]) state[y] = 1, stack.push_back({y, 0});
            }
        }
        if (post.size() != n) return false;
        for (usize x = 0; x < n; ++x)
            for (auto [k, y] : nodes[x].out)
                if (y >= 0) preds[y].push_back(i32(x));
        for (i32 k : nodes_of[h->id])
            if (preds[k].empty()) return false;
        // -1 is the block before the loop
        auto meet = [&](i32 a, i32 b) {
            while (a != b) {
                if (a < 0 || b < 0) return -1;
                if (num[a] < num[b]) a = idom[a];
                else b = idom[b];
            }
            return a;
        };
        for (i32 e : entries) idom[e] = -1;
        for (bool changed = true; changed;) {
            changed = false;
            for (usize k = post.size(); k-- > 0;) {
                i32 x = post[k], d = contains(entries, x) ? -1 : -2;
                for (i32 p : preds[x])
                    if (idom[p] != -2) d = d == -2 ? p : meet(d, p);
                if (d != idom[x]) idom[x] = d, changed = true;
            }
        }
        for (usize x = 0; x < n; ++x)
            for (auto [k, y] : nodes[x].out) {
                if (y < 0 || num[y] < num[x]) continue;
                i32 d = i32(x);
                while (d >= 0 && d != y) d = idom[d];
                if (d != y) return false;
            }
        return true;
    }

    bool plan(Block* h, Vec<i32>& entry_of) {
        conds.clear();
        for (const Block* b : body) {
            Inst* t = b->terminator();
            if (t->op == Op::CondBr && conds.size() < 64 && !uses[b->id] && !contains(conds, t->ops[0]) && invariant(t->ops[0]))
                conds.push_back(t->ops[0]);
        }
        nodes.clear(), work.clear();
        nodes_of.assign(f.blocks.size(), {});
        node_size = 0;
        entry_of.assign(h->preds.size(), -1);
        for (usize k = 0; k < h->preds.size(); ++k)
            if (!inside(h->preds[k]))
                entry_of[k] = enter(h, k, 0, 0, [&](const Inst* o) { return value_index(o->imm); });
        while (!work.empty()) {
            i32 k = take_back(work);
            nodes[k].queued = false;
            visit(k);
            if (nodes.size() > max_state_nodes || node_size > body_size + limit) return false;
        }
        Vec<i32> entries;
        for (i32 e : entry_of)
            if (e >= 0 && !contains(entries, e)) entries.push_back(e);
        if (!worthwhile(h, entries)) return false;
        for (Node& n : nodes) drop_idle_branch(n);
        return true;
    }

    // "if (x) flag = 1;" is only a jump in the copy where the flag is 1 already.
    void drop_idle_branch(Node& n) {
        if (n.out.size() != 2 || n.b->terminator()->op != Op::CondBr) return;
        i32 to[2];
        const Block* via[2];
        for (int e = 0; e < 2; ++e) {
            to[e] = n.out[e].second, via[e] = n.b;
            for (int steps = 0; steps < 4 && to[e] >= 0; ++steps) {
                const Node& y = nodes[to[e]];
                if (y.out.size() != 1 || y.out[0].second < 0 || y.b->insts.size() > 4
                    || !std::all_of(y.b->insts.begin(), y.b->insts.end() - 1, [](const Inst* i) { return is_pure(i->op); }))
                    break;
                via[e] = y.b, to[e] = y.out[0].second;
            }
        }
        if (to[0] < 0 || to[0] != to[1]) return;
        const Node& z = nodes[to[0]];
        usize k0 = pred_index(z.b, via[0]), k1 = pred_index(z.b, via[1]);
        for (const Inst* p : z.b->phis()) {
            i32 w = state_of(p);
            if ((w < 0 || z.vals[w] == no_value) && !same_value(p->ops[k0], p->ops[k1])) return;
        }
        n.out.resize(1);
    }

    Vec<Pair<Inst*, Inst*>> slots; // values that several blocks now define go through memory until the end
    Vec<i32> slot_of;
    Inst* load_slot(Inst* v, Block* b, usize at) {
        Inst* a = slots[slot_of[v->id]].second;
        return IRBuilder(f).at_index(b, at).load(v->ty, v->ty, a);
    }
    [[nodiscard]] bool in_slot(const Inst* v) const { return usize(v->id) < slot_of.size() && slot_of[v->id] >= 0; }

    void rebuild(Block* h, const Vec<i32>& entry_of) {
        usize nb = in.size(), ids = usize(f.next_id);
        Vec<Original> was(nb);
        Vec<i32> index(ids, -1);
        for (Block* b : body) {
            Original& o = was[b->id];
            o.insts = b->insts, o.preds = b->preds.list(), o.succs = b->succs.list();
            for (usize k = 0; k < o.insts.size(); ++k) index[o.insts[k]->id] = i32(k);
        }
        slot_of.assign(ids, -1);
        slots.clear();
        auto splits = [&](const Inst* v) {
            return v->block && inside(v->block) && (nodes_of[v->block->id].size() > 1 || state_of(v) >= 0);
        };
        auto need_slot = [&](Inst* v) {
            if (slot_of[v->id] >= 0) return;
            slot_of[v->id] = i32(slots.size());
            Inst* a = f.new_inst(Op::Alloca, ptr_ty);
            a->imm = ty_size(v->ty);
            slots.push_back({v, a});
        };
        for (Block* b : f.blocks)
            for (Inst* i : b->insts)
                for (usize k = 0; k < i->ops.size(); ++k) {
                    Inst* o = i->ops[k];
                    if (splits(o) && (i->op == Op::Phi ? b->preds[k] != o->block : b != o->block)) need_slot(o);
                }
        // The copies, still with the operands of the original.
        for (Node& n : nodes) {
            bool first = nodes_of[n.b->id][0] == i32(&n - nodes.data());
            n.to = first ? n.b : f.new_block();
            const Original& o = was[n.b->id];
            n.made.reserve(o.insts.size());
            if (first) {
                n.made = o.insts;
                continue;
            }
            n.to->cold = n.b->cold, n.to->hint_cold = n.b->hint_cold, n.to->count = n.b->count;
            for (Inst* i : o.insts) {
                Inst* c = clone_inst(f, i);
                c->ops = i->ops;
                n.made.push_back(c);
            }
        }
        // A state phi with a known value is a constant.
        for (Node& n : nodes)
            for (usize k = 0; k < n.made.size() && was[n.b->id].insts[k]->op == Op::Phi; ++k)
                if (i32 w = state_of(was[n.b->id].insts[k]); w >= 0 && n.vals[w] != no_value)
                    n.made[k] = IRBuilder(f).entry_const(n.made[k]->ty, values[n.vals[w]]);
        // Loads for the uses outside the loop, and the edges that leave it.
        auto end_value = [&](Node& n, Inst* o) -> Inst* {
            if (o->block == n.b && usize(o->id) < ids && index[o->id] >= 0) return n.made[index[o->id]];
            return o;
        };
        struct EndLoad {
            Inst* user;
            usize op;
            Inst* v;
            Block* end;
        };
        Vec<EndLoad> ends;
        auto edge_operand = [&](Inst* user, Node& n, Inst* o) {
            Inst* v = end_value(n, o);
            if (v == o && in_slot(o) && o->block != n.b) ends.push_back({user, user->ops.size(), o, n.to});
            user->ops.push_back(v);
        };
        for (usize bi = 0; bi < nb; ++bi) {
            Block* x = f.blocks[bi];
            if (inside(x)) continue;
            Vec<Pair<Inst*, Inst*>> loaded;
            for (usize k = 0; k < x->insts.size(); ++k) {
                Inst* i = x->insts[k];
                if (i->op == Op::Phi) continue;
                for (usize j = 0; j < i->ops.size(); ++j) {
                    Inst* o = i->ops[j];
                    if (!in_slot(o)) continue;
                    Inst* l = nullptr;
                    for (auto [v, y] : loaded)
                        if (v == o) l = y;
                    if (!l) l = load_slot(o, x, x->count_leading(Op::Phi)), ++k, loaded.push_back({o, l});
                    set_operand(i, j, l);
                }
            }
            if (std::ranges::none_of(x->preds, [&](const Block* p) { return inside(p); })) {
                for (Inst* i : x->phis())
                    for (usize j = 0; j < i->ops.size(); ++j)
                        if (in_slot(i->ops[j])) ends.push_back({i, j, i->ops[j], x->preds[j]});
                continue;
            }
            BlockList old = x->preds.list(), preds;
            Vec<Inst*> phis;
            Vec<Vec<Inst*>> ops;
            for (Inst* i : x->phis()) phis.push_back(i), ops.push_back(Vec<Inst*>(i->ops.begin(), i->ops.end())), i->ops.clear();
            for (usize j = 0; j < old.size(); ++j) {
                if (!inside(old[j])) {
                    preds.push_back(old[j]);
                    for (usize p = 0; p < phis.size(); ++p) {
                        if (in_slot(ops[p][j])) ends.push_back({phis[p], phis[p]->ops.size(), ops[p][j], old[j]});
                        phis[p]->ops.push_back(ops[p][j]);
                    }
                    continue;
                }
                for (i32 nk : nodes_of[old[j]->id])
                    for (auto [k, to] : nodes[nk].out)
                        if (was[old[j]->id].succs[k] == x) {
                            preds.push_back(nodes[nk].to);
                            for (usize p = 0; p < phis.size(); ++p) edge_operand(phis[p], nodes[nk], ops[p][j]);
                        }
            }
            x->preds = preds;
            for (Inst* i : phis) touch(i);
        }
        for (Block* b : body)
            if (nodes_of[b->id].empty()) {
                b->truncate(0);
                IRBuilder(f, b).make(Op::Unreachable, Ty::None);
                b->succs.clear(), b->preds.clear();
            }
        // The blocks themselves.
        Vec<BlockList> preds(nodes.size());
        Vec<Vec<Pair<i32, usize>>> from(nodes.size()); // node (-1: outside) and place in the original's preds
        for (usize k = 0; k < entry_of.size(); ++k)
            if (entry_of[k] >= 0) {
                Block* p = was[h->id].preds[k];
                preds[entry_of[k]].push_back(p), from[entry_of[k]].push_back({-1, k});
                Block* to = nodes[entry_of[k]].to;
                if (to != h) p->succs.replace(h, to);
            }
        for (usize x = 0; x < nodes.size(); ++x)
            for (auto [k, y] : nodes[x].out)
                if (y >= 0) {
                    preds[y].push_back(nodes[x].to);
                    from[y].push_back({i32(x), pred_index_of(was[nodes[y].b->id].preds, nodes[x].b)});
                }
        for (usize x = 0; x < nodes.size(); ++x) {
            Node& n = nodes[x];
            const Original& o = was[n.b->id];
            Vec<Inst*> out, stores;
            Vec<Pair<Inst*, Inst*>> loaded;
            auto keep = [&](usize k, Inst* i) {
                out.push_back(i);
                if (Inst* v = o.insts[k]; in_slot(v)) {
                    Inst* s = f.new_inst(Op::Store, Ty::None);
                    s->mem = v->ty;
                    s->ops = {slots[slot_of[v->id]].second, i};
                    (v->op == Op::Phi ? stores : out).push_back(s);
                }
            };
            usize phis = 0;
            while (phis < o.insts.size() && o.insts[phis]->op == Op::Phi) ++phis;
            for (usize k = 0; k < phis; ++k) {
                keep(k, n.made[k]);
                if (n.made[k]->op != Op::Phi) std::erase(out, n.made[k]);
            }
            out.insert(out.end(), stores.begin(), stores.end());
            for (usize k = phis; k < o.insts.size(); ++k) {
                Inst* i = n.made[k];
                if (k + 1 == o.insts.size() && n.out.size() < o.succs.size()) {
                    i->op = Op::Br, i->ops.clear(), i->imm = 0;
                }
                for (Inst*& p : i->ops) {
                    if (p->block == n.b && usize(p->id) < ids && index[p->id] >= 0) {
                        p = n.made[index[p->id]];
                    } else if (in_slot(p)) {
                        Inst* l = nullptr;
                        for (auto [v, y] : loaded)
                            if (v == p) l = y;
                        if (!l) {
                            l = f.new_inst(Op::Load, p->ty);
                            l->mem = p->ty;
                            l->ops = {slots[slot_of[p->id]].second};
                            loaded.push_back({p, l});
                            out.push_back(l);
                        }
                        p = l;
                    }
                }
                keep(k, i);
            }
            n.made.shrink_to_fit();
            pending.push_back(std::move(out));
        }
        // Phi operands need the final values of all blocks.
        for (usize x = 0; x < nodes.size(); ++x) {
            Node& n = nodes[x];
            const Original& o = was[n.b->id];
            for (usize k = 0; k < o.insts.size() && o.insts[k]->op == Op::Phi; ++k) {
                Inst* p = n.made[k];
                if (p->op != Op::Phi) continue;
                OpList ops = p->ops;
                p->ops.clear();
                for (auto [y, j] : from[x]) {
                    if (y >= 0) {
                        edge_operand(p, nodes[y], ops[j]);
                        continue;
                    }
                    if (in_slot(ops[j])) ends.push_back({p, p->ops.size(), ops[j], o.preds[j]});
                    p->ops.push_back(ops[j]);
                }
            }
        }
        for (usize x = 0; x < nodes.size(); ++x) {
            Node& n = nodes[x];
            BlockList succs;
            for (auto [k, y] : n.out) succs.push_back(y >= 0 ? nodes[y].to : was[n.b->id].succs[k]);
            n.to->set_insts(std::move(pending[x]));
            for (Inst* i : n.to->insts) i->block = n.to, touch(i);
            n.to->succs = succs;
            n.to->preds = preds[x];
        }
        pending.clear();
        Vec<Pair<Pair<Inst*, Block*>, Inst*>> end_loads;
        for (const EndLoad& e : ends) {
            Inst* l = nullptr;
            for (auto& [key, y] : end_loads)
                if (key.first == e.v && key.second == e.end) l = y;
            if (!l) l = load_slot(e.v, e.end, e.end->insts.size() - 1), end_loads.push_back({{e.v, e.end}, l});
            set_operand(e.user, e.op, l);
        }
        Vec<Inst*> allocas;
        for (auto [v, a] : slots) allocas.push_back(a);
        f.blocks[0]->insert_range(0, allocas.begin(), allocas.end());
        f.cfg_changed();
        remove_unreachable(f);
        if (!allocas.empty()) promote_allocas(f, &allocas);
        remove_trivial_phis(f);
    }
    Vec<Vec<Inst*>> pending;
    static usize pred_index_of(const BlockList& l, const Block* b) { return usize(find(l, b) - l.begin()); }

    static bool copyable(const Inst* i) {
        if (i->op != Op::Syscall) return i->op != Op::Alloca && !is_ivec_ty(i->ty);
        AsmOp k = asm_kind(i);
        return (k >= AsmOp::Barrier && k <= AsmOp::AtomicXor) || k == AsmOp::Trap || k == AsmOp::Pause;
    }
    bool collect_body(Block* h) {
        body_size = 0;
        body.assign(1, h);
        in[h->id] = 1;
        Vec<Block*> todo(latches.begin(), latches.end());
        while (!todo.empty()) {
            Block* x = take_back(todo);
            if (in[x->id]) continue;
            in[x->id] = 1, body.push_back(x);
            for (Block* p : x->preds) todo.push_back(p);
        }
        sort(body, [](const Block* x, const Block* y) { return x->rpo < y->rpo; });
        for (const Block* b : body) {
            const Inst* t = b->terminator();
            body_size += b->insts.size();
            if (body_size > max_state_loop_insts || b == f.blocks[0] || b->in_handler || b->dispatch || !t) return false;
            for (usize k = 1; k < b->succs.size(); ++k)
                for (usize j = 0; j < k; ++j)
                    if (b->succs[j] == b->succs[k]) return false;
            for (const Inst* i : b->insts)
                if (!copyable(i)) return false;
        }
        return true;
    }

    static bool may_have_state(const Block* h) {
        for (const Inst* p : h->phis()) {
            if (p->ty != Ty::I32 && p->ty != Ty::I64) continue;
            bool constant = false, ok = true;
            for (const Inst* o : p->ops) constant |= o->is_const(), ok &= o->is_const() || o->op == Op::Phi;
            if (constant && ok) return true;
        }
        return false;
    }

    bool once() {
        compute_rpo(f);
        compute_dominators(f);
        Vec<i32> entry_of;
        for (usize k = 1; k < f.blocks.size(); ++k) {
            Block* h = f.blocks[k];
            if (h->preds.size() < 2 || !may_have_state(h)) continue;
            loop_entries(h, latches, outside);
            if (latches.empty() || outside.empty()
                || std::ranges::any_of(outside, [&](const Block* p) { return p->rpo >= h->rpo; }))
                continue;
            in.assign(f.blocks.size(), 0);
            limit = min(max_state_growth, max_state_function_growth - min(growth, max_state_function_growth));
            if (!collect_body(h) || !collect_web(h) || !find_tests() || !live[h->id] || !plan(h, entry_of)) continue;
            growth += node_size > body_size ? node_size - body_size : 0;
            rebuild(h, entry_of);
            return true;
        }
        return false;
    }
};

}

bool split_loop_states(Function& f) {
    if (f.calls_setjmp || std::ranges::none_of(f.blocks, [](const Block* b) {
            return b->preds.size() > 1 && LoopStates::may_have_state(b);
        }))
        return false;
    LoopStates s(f);
    bool changed = false;
    for (int n = 0; n < max_state_loops && s.once(); ++n) changed = true;
    return changed;
}

// After "i = i + 1", p[i] was made to read (p + the old i) + 1. If nothing else needs the old i there, reading p + i
// again saves the loop a second counter, and a copy on each way to the next round.
bool address_by_counters(Function& f) {
    auto candidate = [](const Inst* u) {
        if (u->op != Op::Add || u->ty != Ty::I64 || !u->ops[1]->is_const()) return false;
        const Inst* a = u->ops[0];
        return a->op == Op::Add && a->ty == Ty::I64 && !a->ops[1]->is_const()
            && (a->ops[0]->op == Op::Phi || a->ops[1]->op == Op::Phi);
    };
    if (!any_inst(f, candidate)) return false;
    compute_rpo(f); // may replace f.blocks, so not during the walk below
    compute_dominators(f);
    Vec<u32> uses;
    count_operand_uses(f, uses);
    bool any = false;
    for (Inst* u : insts_of(f)) {
        if (!candidate(u)) continue;
        Inst* a = u->ops[0];
        for (int side = 0; side < 2; ++side) {
            Inst* i = a->ops[side];
            if (i->op != Op::Phi) continue;
            auto next = std::ranges::find_if(i->ops, [&](const Inst* o) {
                return o->op == Op::Add && o->ops[0] == i && o->ops[1]->is_const(u->ops[1]->imm) && o->block != u->block;
            });
            if (next == i->ops.end()) continue;
            if (uses[a->id] != 1 || !dominates((*next)->block, u->block)) continue;
            u->drop_ub_flags();
            set_operands(u, {a->ops[1 - side], *next});
            any = true;
            break;
        }
    }
    return any;
}

}
