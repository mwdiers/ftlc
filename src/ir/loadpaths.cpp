// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#include "ir/alias.h"
#include "ir/cfg.h"
#include "ir/passes.h"

namespace Ftl::IR {
namespace {

// Replaces a load whose value is already in a register on the paths that lead to it: stored there, or loaded
// before. Paths that lack the value, after a call for instance, load it at their end, provided they go on to
// the load, so no path loads more often than before.
class PathLoads {
   public:
    explicit PathLoads(Function& f) : f_(f), repl_(f) {}

    bool run() {
        usize nb = f_.blocks.size();
        if (nb < 3 || nb > 4000) return false;
        collect();
        if (mem_.size() < 2) return false;
        seen_.assign(nb, 0);
        slot_.assign(nb, 0);
        for (usize k = 0; k < nb && work_ < 400000; ++k) {
            Block* b = f_.blocks[k];
            if (b->preds.empty() || first_[k] == first_[k + 1]) continue;
            for (u32 m = first_[k]; m < first_[k + 1]; ++m) {
                Inst* l = mem_[m];
                if ((l->op != Op::Load && l->op != Op::Store) || m - first_[k] >= 64) break;
                if (l->op != Op::Load || !scalar(l->ty) || !from_top(b, m, l)) continue;
                changed_ |= replace(b, l);
            }
        }
        if (!changed_) return false;
        insert_loads();
        repl_.apply(f_, true);
        return true;
    }

   private:
    struct Edge {
        Block* from;
        Block* to;
        Inst* load;
        bool shared = false;
    };
    enum class End : u8 { Known, Lacking, Open };

    Function& f_;
    Replacer repl_;
    Vec<Inst*> mem_;
    Vec<u32> first_;
    Vec<u32> seen_, slot_;
    u32 epoch_ = 0;
    usize work_ = 0;
    bool changed_ = false;
    Vec<Edge> edges_;

    static bool scalar(Ty t) { return t == Ty::I32 || t == Ty::I64 || t == Ty::F32 || t == Ty::F64; }

    void collect() {
        for (const Block* b : f_.blocks) {
            first_.push_back(u32(mem_.size()));
            for (Inst* i : b->insts)
                if (i->op == Op::Load || i->op == Op::Store || stops(i)) mem_.push_back(i);
        }
        first_.push_back(u32(mem_.size()));
    }
    static bool stops(const Inst* i) {
        return i->op == Op::Call || i->op == Op::Syscall || i->op == Op::MemCopy || div_may_trap(i)
            || (i->op == Op::VMem && !is_prefetch(i));
    }
    static bool apart(const Inst* s, const Inst* l, BaseOffset<Inst> at) {
        if (tbaa_disjoint(s, l)) return true;
        BaseOffset<Inst> a = base_offset(s->ops[0]);
        if (a.base == at.base) return a.off + i64(ty_size(s->mem)) <= at.off || at.off + i64(ty_size(l->mem)) <= a.off;
        return a.base->op == Op::Alloca && at.base->op == Op::Alloca;
    }
    static bool alike(const Inst* x, const Inst* l, BaseOffset<Inst> at) {
        if (x->mem != l->mem) return false;
        BaseOffset<Inst> a = base_offset(x->ops[0]);
        return a.base == at.base && a.off == at.off;
    }
    // The value the location has after `x`, or null; `ended` says that `x` ends the search.
    Inst* value_after(Inst* x, const Inst* l, BaseOffset<Inst> at, bool& ended) const {
        ended = true;
        if (x->op == Op::Load) {
            if (x->ty == l->ty && x->mem_signed == l->mem_signed && alike(x, l, at)) return x;
            ended = false;
            return nullptr;
        }
        if (x->op != Op::Store) return nullptr;
        if (!x->lifetime && l->mem == l->ty && x->ops[1]->ty == l->ty && alike(x, l, at)) return x->ops[1];
        ended = x->lifetime || !apart(x, l, at);
        return nullptr;
    }
    bool from_top(const Block* b, u32 m, const Inst* l) const {
        BaseOffset<Inst> at = base_offset(l->ops[0]);
        if (at.base->block == b) return false;
        for (u32 k = first_[usize(b->id)]; k < m; ++k) {
            bool ended;
            if (value_after(mem_[k], l, at, ended) || ended) return false;
        }
        return true;
    }

    struct Seen {
        Block* b;
        End end;
        Inst* out;
        Inst* in;
        bool reaches;
    };
    Vec<Seen> region_;
    Vec<Block*> open_;

    void enter(Block* b, const Inst* l, BaseOffset<Inst> at) {
        usize id = usize(b->id);
        if (seen_[id] == epoch_) return;
        seen_[id] = epoch_, slot_[id] = u32(region_.size());
        Seen s{b, End::Open, nullptr, nullptr, true};
        for (u32 k = first_[id + 1]; k-- > first_[id];) {
            bool ended;
            ++work_;
            s.out = value_after(mem_[k], l, at, ended);
            if (!ended) continue;
            s.end = s.out ? End::Known : End::Lacking;
            break;
        }
        if (s.end == End::Open && (b->preds.empty() || at.base->block == b)) s.end = End::Lacking;
        region_.push_back(s);
    }
    Seen& at(const Block* b) { return region_[slot_[usize(b->id)]]; }
    bool known(const Block* b) const { return seen_[usize(b->id)] == epoch_; }

    bool replace(Block* b, Inst* l) {
        constexpr usize max_blocks = 40, max_unknown = 12, max_loads = 3;
        BaseOffset<Inst> where = base_offset(l->ops[0]);
        ++epoch_;
        region_.clear();
        // The block of the load itself: what holds at its top is wanted, what holds at its end may be asked too.
        enter(b, l, where);
        usize known_ends = 0, lacking = 0;
        open_.assign(1, b);
        while (!open_.empty()) {
            Block* x = take_back(open_);
            for (Block* p : x->preds) {
                bool fresh = !known(p);
                enter(p, l, where);
                if (!fresh && p != b) continue;
                End e = at(p).end;
                known_ends += e == End::Known && (fresh || p == b), lacking += e == End::Lacking;
                if (e == End::Open && fresh) open_.push_back(p);
            }
            if (region_.size() > (known_ends ? max_blocks : max_unknown) || lacking > max_loads) return false;
        }
        if (!known_ends) return false;
        if (lacking && !reached_from_all(b, l, where)) return false;
        Vec<Edge> fresh;
        if (lacking && !place_loads(b, l, fresh)) return false;

        Vec<Inst*> phis;
        Vec<Block*> chain;
        for (usize k = 0; k < region_.size(); ++k) {
            Seen& s = region_[k];
            if ((s.b == b || s.end == End::Open) && s.b->preds.size() > 1) {
                s.in = f_.new_inst(Op::Phi, l->ty);
                phis.push_back(s.in);
            }
        }
        auto after = [&](Block* p, Block* to) -> Inst* {
            Inst* v = nullptr;
            chain.clear();
            for (Block* x = p;; to = x, x = x->preds[0]) {
                Seen& s = at(x);
                if (s.end == End::Known) v = s.out;
                else if (s.end == End::Lacking) {
                    for (const Edge& e : fresh)
                        if (e.from == x && e.to == to) v = e.load;
                } else if (s.in) v = s.in;
                if (v) break;
            }
            return v;
        };
        usize np = 0;
        for (Seen& s : region_) {
            if (!s.in) continue;
            Inst* phi = phis[np++];
            for (Block* p : s.b->preds) add_operand(phi, after(p, s.b));
        }
        Inst* v = b->preds.size() > 1 ? at(b).in : after(b->preds[0], b);
        repl_.set(l, v);
        drop_single_valued(phis, l);
        for (Seen& s : region_)
            if (s.in && !s.in->dead) s.b->insert_at(0, s.in);
        for (Edge& e : fresh)
            if (!e.shared) edges_.push_back(e);
        kill(l);
        return true;
    }

    // Whether `n`, or every block after it, loads the location before anything could stop or change it.
    bool loads_too(const Block* n, const Inst* l, BaseOffset<Inst> at, int depth = 0) const {
        if (at.base->block == n) return false;
        usize id = usize(n->id);
        for (u32 k = first_[id]; k < first_[id + 1]; ++k) {
            bool ended;
            Inst* v = value_after(mem_[k], l, at, ended);
            if (ended) return v && mem_[k]->op == Op::Load;
        }
        if (depth == 2 || n->succs.empty()) return false;
        for (const Block* s : n->succs)
            if (!loads_too(s, l, at, depth + 1)) return false;
        return true;
    }

    // Whether every path from a place that gets a load goes on to the load it replaces, or to another one of the
    // same location.
    bool reached_from_all(const Block* b, const Inst* l, BaseOffset<Inst> at_l) {
        for (bool again = true; again;) {
            again = false;
            for (Seen& s : region_) {
                if (s.b == b || !s.reaches || s.end != End::Open) continue;
                for (const Block* n : s.b->succs)
                    if (n != b && (!known(n) || at(n).end != End::Open || !at(n).reaches) && !loads_too(n, l, at_l))
                        s.reaches = false;
                again |= !s.reaches;
            }
        }
        for (const Seen& s : region_) {
            if (s.b != b && s.end != End::Open) continue;
            for (const Block* p : s.b->preds)
                if (at(p).end == End::Lacking && s.b != b && !s.reaches) return false;
        }
        return true;
    }

    bool place_loads(Block* b, const Inst* l, Vec<Edge>& fresh) {
        for (const Seen& s : region_) {
            if (s.b != b && s.end != End::Open) continue;
            for (Block* p : s.b->preds) {
                if (at(p).end != End::Lacking) continue;
                if (any_of(fresh, [&](const Edge& e) { return e.from == p && e.to == s.b; })) return false;
                fresh.push_back({p, s.b, nullptr});
            }
        }
        if (fresh.size() > 3) return false;
        for (Edge& e : fresh) {
            const Edge* same = find_if(edges_, [&](const Edge& o) {
                return o.from == e.from && o.to == e.to && o.load->ty == l->ty && o.load->mem_signed == l->mem_signed
                    && alike(o.load, l, base_offset(l->ops[0]));
            });
            if (same != edges_.end()) {
                e.load = same->load, e.shared = true;
                continue;
            }
            e.load = f_.new_inst(Op::Load, l->ty);
            e.load->mem = l->mem, e.load->mem_signed = l->mem_signed;
            e.load->tbaa = l->tbaa, e.load->boolean = l->boolean;
            set_operands(e.load, {l->ops[0]});
        }
        return true;
    }

    void drop_single_valued(const Vec<Inst*>& phis, const Inst* l) {
        for (bool again = true; again;) {
            again = false;
            for (Inst* phi : phis) {
                if (phi->dead) continue;
                Inst* only = nullptr;
                bool one = true;
                for (Inst* o : phi->ops) {
                    o = repl_.resolve(o);
                    if (o == phi || o == only) continue;
                    one &= !only;
                    only = o;
                }
                if (!one || !only || only == l) continue;
                repl_.set(phi, only);
                kill(phi);
                again = true;
            }
        }
    }

    void insert_loads() {
        if (edges_.empty()) return;
        compute_dominators(f_);
        Vec<Edge> mids;
        for (Edge& e : edges_) {
            Block* to = e.from;
            if (e.from->succs.size() > 1) {
                to = nullptr;
                for (const Edge& m : mids)
                    if (m.from == e.from && m.to == e.to) to = m.load->block;
                if (!to) {
                    to = split_edge(f_, e.from, usize(find(e.from->succs, e.to) - e.from->succs.begin()));
                    to->idom = e.from, to->rpo = e.from->rpo;
                }
                mids.push_back(e);
            }
            Inst* a = e.load->ops[0];
            if (a->block != e.from && a->block != to && !dominates(a->block, e.from)) {
                BaseOffset<Inst> at = base_offset(a);
                IRBuilder ib = IRBuilder(f_).before_terminator(to);
                set_operand(e.load, 0, ib.offset(at.base, at.off));
            }
            to->insert_before_terminator(e.load);
        }
    }
};

}

bool reuse_values_over_paths(Function& f) {
    if (f.calls_setjmp) return false;
    compute_rpo(f);
    return PathLoads(f).run();
}

}
