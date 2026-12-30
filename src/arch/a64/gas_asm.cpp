// MIT License, see LICENSE

#include "arch/a64/gas_asm.h"
#include "arch/a64/sve_table.h"
#include "arch/a64/sys_names.h"
#include "arch/a64/a64_asm.h"

#include <cctype>

namespace Ftl {
namespace {

struct A64Gas {
    enum class K : u8 { None, Gpr, Vec, Scalar, Elem, List, Lanes, Imm, Fp, Mem, Shift, Label };
    struct Op {
        K kind = K::None;
        u32 reg = 0;
        bool x = false, sp = false;     // Gpr: 64-bit, the stack pointer
        u32 size = 0;                   // Vec, Scalar, Elem, List: log2 of the element's bytes
        bool q = false;                 // Vec, List: 128-bit
        u32 count = 0;                  // List
        i64 imm = 0;                    // Imm, Elem: the lane, Mem: the offset, Shift: the amount
        u32 index = 0;                  // Mem: the index register
        bool has_index = false, index_x = true, pre = false, amount = false;
        u32 ext = 0;                    // Shift, Mem: 0-3 lsl lsr asr ror, 8 + option for uxtb...sxtx
        f64 fp = 0;                     // Fp
        StringView text, sym;           // sym: the text of a symbol with @PAGE, @PAGEOFF, :lo12:
    };
    struct Label { String name; usize pos, stmt; };
    struct Fixup { String label; u32 at; usize stmt; char kind; i64 add = 0; };
    struct Literal { u64 value; bool x; usize n; };
    Vec<Literal> literals;
    usize n_literals = 0;

    String& out;
    Vec<AsmSymRef>* ext;
    const UnorderedSet<String>* exported = nullptr;
    Vec<Label> labels;
    Vec<Fixup> fixups;
    struct Difference { AsmDifference of; u32 at; usize stmt; int width; };
    Vec<Difference> differences;
    String err;
    usize stmt_no = 0, max_align = 4;
    Vec<Op> o;
    String name_text;
    StringView name;

    void fail(const String& why) { if (err.empty()) err = why; }
    void ins(u32 w) { for (int k = 0; k < 4; ++k) out += char(w >> (8 * k)); }
    void bad() { fail("unsupported operands for '" + String(name) + "'"); }

    static bool digits(StringView s, u32& v, u32 max) {
        if (s.empty() || s.size() > 2 || !std::ranges::all_of(s, [](char c) { return c >= '0' && c <= '9'; })) return false;
        v = 0;
        for (char c : s) v = v * 10 + u32(c - '0');
        return v <= max;
    }
    static bool arrangement(StringView s, u32& size, bool& q) {
        static constexpr StringView names[] = {"8b", "16b", "4h", "8h", "2s", "4s", "1d", "2d", "", "1q", "2h"};
        for (u32 k = 0; k < 11; ++k)
            if (!s.empty() && s == names[k]) return size = k / 2, q = k & 1, true;
        return false;
    }
    static bool ext_of(StringView text, u32& e) {
        String low = lower(text);
        StringView s = low;
        static constexpr StringView names[] = {"lsl", "lsr", "asr", "ror", "msl", "", "", "", "uxtb", "uxth", "uxtw", "uxtx",
                                               "sxtb", "sxth", "sxtw", "sxtx"};
        for (u32 k = 0; k < 16; ++k)
            if (!s.empty() && s == names[k]) return e = k, true;
        return false;
    }
    static String lower(StringView s) { // register names and mnemonics may be in capitals
        String r(s);
        for (char& c : r) c = char(std::tolower(u8(c)));
        return r;
    }
    static bool gpr(StringView text, Op& p) {
        if (text.size() < 2 || text.size() > 3) return false;
        String low = lower(text);
        StringView s = low;
        p.kind = K::Gpr;
        if (s == "sp" || s == "wsp") return p.reg = 31, p.sp = true, p.x = s == "sp", true;
        if (s == "xzr" || s == "wzr") return p.reg = 31, p.x = s[0] == 'x', true;
        if (s == "lr") return p.reg = 30, p.x = true;
        return s.size() >= 2 && (s[0] == 'x' || s[0] == 'w') && digits(s.substr(1), p.reg, 30) && (p.x = s[0] == 'x', true);
    }
    static bool vreg(StringView text, Op& p) {
        String low = lower(text);
        StringView s = low;
        if (s.size() < 2) return false;
        static constexpr StringView scalars = "bhsdq";
        if (usize c = scalars.find(s[0]); c != StringView::npos && digits(s.substr(1), p.reg, 31))
            return p.kind = K::Scalar, p.size = u32(c), true;
        if (s[0] != 'v') return false;
        usize dot = s.find('.');
        if (dot == StringView::npos || !digits(s.substr(1, dot - 1), p.reg, 31)) return false;
        StringView a = s.substr(dot + 1);
        if (usize br = a.find('['); br != StringView::npos) {
            StringView t = asm_trim(a.substr(0, br));
            if (t == "4b" || t == "2h") t = "s"; // the group that a dot product takes
            usize c = t.size() == 1 ? StringView("bhsd").find(t[0]) : StringView::npos;
            if (c == StringView::npos || a.back() != ']' || !asm_number(asm_trim(a.substr(br + 1, a.size() - br - 2)), p.imm))
                return false;
            p.kind = K::Elem, p.size = u32(c);
            return p.imm >= 0 && p.imm < (16 >> p.size);
        }
        p.kind = K::Vec;
        return arrangement(a, p.size, p.q);
    }
    static bool lane_reg(StringView text, u32& reg, u32& size) { // v0.s
        String low = lower(text);
        StringView s = low;
        usize dot = s.find('.');
        usize c = dot != StringView::npos && s.size() == dot + 2 ? StringView("bhsd").find(s[dot + 1]) : StringView::npos;
        return size = u32(c), c != StringView::npos && s[0] == 'v' && digits(s.substr(1, dot - 1), reg, 31);
    }
    static Vec<StringView> split(StringView s) {
        Vec<StringView> r;
        int depth = 0;
        usize from = 0;
        for (usize k = 0; k <= s.size() && !s.empty(); ++k) {
            if (k < s.size() && (s[k] == '[' || s[k] == '{' || s[k] == '(')) ++depth;
            if (k < s.size() && (s[k] == ']' || s[k] == '}' || s[k] == ')')) --depth;
            if (k == s.size() || (s[k] == ',' && !depth)) r.push_back(asm_trim(s.substr(from, k - from))), from = k + 1;
        }
        return r;
    }
    bool shift(StringView s, Op& p) {
        usize e = 0;
        while (e < s.size() && std::isalpha(u8(s[e]))) ++e;
        if (!ext_of(s.substr(0, e), p.ext)) return false;
        p.kind = K::Shift;
        StringView n = asm_trim(s.substr(e));
        p.amount = !n.empty();
        return n.empty() ? p.ext >= 8 : asm_number(n, p.imm);
    }
    bool memory(StringView s, Op& p) {
        p.kind = K::Mem;
        if (s.ends_with('!')) p.pre = true, s = asm_trim(s.substr(0, s.size() - 1));
        if (!s.ends_with(']')) return false;
        Vec<StringView> f = split(asm_trim(s.substr(1, s.size() - 2)));
        Op b, i;
        if (f.empty() || !gpr(f[0], b) || !b.x || (b.reg == 31 && !b.sp)) return false;
        p.reg = b.reg;
        if (f.size() == 1) return !p.pre;
        if (gpr(f[1], i)) {
            p.index = i.reg, p.has_index = true, p.index_x = i.x, p.ext = i.x ? 11 : 10;
            if (i.sp || p.pre || f.size() > 3) return false;
            if (f.size() == 2) return i.x;
            Op x;
            if (!shift(f[2], x) || (x.ext != 0 && x.ext != 10 && x.ext != 11 && x.ext != 14 && x.ext != 15)) return false;
            p.ext = x.ext ? x.ext : 11, p.imm = x.imm, p.amount = x.amount;
            return i.x == bool(p.ext & 1);
        }
        if (f.size() == 2 && (f[1].contains('@') || f[1].starts_with(":lo12:") || f[1].starts_with(":got_lo12:"))) return p.sym = f[1], !p.pre;
        return f.size() == 2 && asm_number(f[1], p.imm);
    }
    // `sym`, `sym+expr`, `sym-expr`, with @PAGE or @PAGEOFF behind or :lo12: before it.
    bool symbol(StringView s, char kind, u32 w) {
        s = asm_trim(s);
        String turned; // sym@PAGE+8: sym+8@PAGE
        if (usize at = s.find('@'), plus = at == StringView::npos ? at : s.find_first_of("+-", at); plus != StringView::npos)
            s = turned = String(s.substr(0, at)) + String(s.substr(plus)) + String(asm_trim(s.substr(at, plus - at)));
        for (StringView x : {StringView("@PAGEOFF"), StringView("@PAGE"), StringView("@GOTPAGEOFF"), StringView("@GOTPAGE")})
            if (s.ends_with(x)) { // there is no GOT: a load from it computes the address, as linkers do
                if (x.ends_with("PAGE") != (kind == 'P')) return false;
                s = asm_trim(s.substr(0, s.size() - x.size()));
                break;
            }
        for (StringView x : {StringView(":lo12:"), StringView(":got_lo12:"), StringView(":got:")})
            if (s.starts_with(x)) {
                if ((x == ":got:") != (kind == 'P')) return false;
                s = asm_trim(s.substr(x.size()));
                break;
            }
        usize e = 0;
        while (e < s.size() && (std::isalnum(u8(s[e])) || s[e] == '_' || s[e] == '.' || s[e] == '$')) ++e;
        i64 add = 0;
        if (e == 0 || (e < s.size() && !asm_number(s.substr(e), add))) return false;
        fixups.push_back({String(s.substr(0, e)), u32(out.size()), stmt_no, kind, add});
        ins(w);
        return true;
    }
    void pool() {
        if (literals.empty()) return;
        for (const Literal& l : literals) {
            while (l.x && out.size() % 8) ins(0xD503201Fu);
            labels.push_back({".Lftl_literal" + std::to_string(l.n), out.size(), stmt_no});
            ins(u32(l.value));
            if (l.x) ins(u32(l.value >> 32));
        }
        literals.clear();
        max_align = max(max_align, usize{8});
    }
    bool operand(StringView s, Op& p) {
        p.text = s;
        if (s.empty()) return false;
        if (s[0] == '[') return memory(s, p);
        if (s[0] == '{' && s.back() == ']') {
            usize e = s.find('}');
            if (e == StringView::npos) return false;
            StringView ix = asm_trim(s.substr(e + 1));
            Vec<StringView> f = split(asm_trim(s.substr(1, e - 1)));
            u32 reg = 0, size = 0;
            for (usize k = 0; k < f.size(); ++k) {
                if (!lane_reg(f[k], reg, size) || (k && (reg != ((p.reg + k) & 31) || size != p.size))) return false;
                if (!k) p.reg = reg, p.size = size;
            }
            p.kind = K::Lanes, p.count = u32(f.size());
            return ix[0] == '[' && asm_number(asm_trim(ix.substr(1, ix.size() - 2)), p.imm) && p.count >= 1 && p.count <= 4
                && p.imm >= 0 && p.imm < (16 >> p.size);
        }
        if (s[0] == '{') {
            if (s.back() != '}') return false;
            StringView in = asm_trim(s.substr(1, s.size() - 2));
            Vec<StringView> f = split(in);
            Op first, v;
            if (usize dash = in.find('-'); f.size() == 1 && dash != StringView::npos) {
                if (!vreg(asm_trim(in.substr(0, dash)), first) || !vreg(asm_trim(in.substr(dash + 1)), v)
                    || v.size != first.size || v.q != first.q) return false;
                p.count = ((v.reg - first.reg) & 31) + 1;
            } else {
                for (usize k = 0; k < f.size(); ++k) {
                    if (!vreg(f[k], v)) return false;
                    if (k == 0) first = v;
                    else if (v.reg != ((first.reg + k) & 31) || v.size != first.size || v.q != first.q) return false;
                }
                p.count = u32(f.size());
            }
            p.kind = K::List, p.reg = first.reg, p.size = first.size, p.q = first.q;
            return first.kind == K::Vec && p.count >= 1 && p.count <= 4;
        }
        if (gpr(s, p) || vreg(s, p)) return true;
        p.kind = K::None, p.reg = 0, p.x = p.sp = false;
        if (shift(s, p)) return true;
        p.ext = 0, p.amount = false;
        if (asm_number(s, p.imm)) return p.kind = K::Imm, true;
        if (std::isdigit(u8(s[0])) || (s.size() > 1 && (s[0] == '-' || s[0] == '+' || s[0] == '.') && (std::isdigit(u8(s[1])) || s[1] == '.'))) {
            String t(s);
            char* end = nullptr;
            p.fp = std::strtod(t.c_str(), &end);
            if (!*end) return p.kind = K::Fp, true;
        }
        p.kind = K::Label;
        return true;
    }

    bool is(std::initializer_list<K> ks) const {
        if (o.size() != ks.size()) return false;
        usize k = 0;
        for (K want : ks) if (o[k++].kind != want) return false;
        return true;
    }
    static int find(StringView n, std::initializer_list<StringView> names) {
        int k = 0;
        for (StringView s : names) {
            if (s == n) return k;
            ++k;
        }
        return -1;
    }
    static bool same(const Op& a, const Op& b) { return a.size == b.size && a.q == b.q; }
    static u32 vq(const Op& a) { return u32(a.q) << 30; }
    static Op zr(bool x) { Op p; p.kind = K::Gpr, p.reg = 31, p.x = x; return p; }
    static int condition(StringView text) {
        String low = lower(text);
        StringView s = low;
        int c = find(s, {"eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al", "nv"});
        return c >= 0 ? c : s == "cs" ? 2 : s == "cc" ? 3 : -1;
    }

    bool add_sub() {
        int k = find(name, {"add", "adds", "sub", "subs", "cmn", "cmp"});
        if (k < 0) return false;
        if (o.empty() || o[0].kind != K::Gpr) return false;
        bool sub = k == 2 || k == 3 || k == 5, s = k == 1 || k == 3 || k >= 4;
        if (k >= 4) o.insert(o.begin(), zr(o[0].x));
        if (o.size() < 3 || o.size() > 4 || o[1].kind != K::Gpr || o[1].x != o[0].x) return bad(), true;
        u32 sf = u32(o[0].x) << 31, rd = o[0].reg, rn = o[1].reg;
        bool shifted = o.size() == 4;
        if (k == 0 && !shifted && o[2].kind == K::Label)
            return (o[0].x && symbol(o[2].text, 'L', 0x91000000u | rn << 5 | rd)) || (bad(), true);
        if (shifted && o[3].kind != K::Shift) return bad(), true;
        if (o[2].kind == K::Imm) {
            i64 v = o[2].imm;
            u32 sh = shifted && o[3].imm == 12 ? 1 : 0;
            if (shifted && (o[3].ext != 0 || (o[3].imm != 0 && o[3].imm != 12))) return bad(), true;
            if (v < 0) v = -v, sub = !sub;
            if (!shifted && v > 4095 && !(v & 4095)) v >>= 12, sh = 1;
            bool zr_operand = (rn == 31 && !o[1].sp) || (rd == 31 && !o[0].sp && !s) || (o[0].sp && s);
            if (v > 4095 || zr_operand) return bad(), true;
            ins(0x11000000u | sf | u32(sub) << 30 | u32(s) << 29 | sh << 22 | u32(v) << 10 | rn << 5 | rd);
            return true;
        }
        if (o[2].kind != K::Gpr || o[2].sp) return bad(), true;
        u32 rm = o[2].reg << 16, ext = shifted ? o[3].ext : 0, amt = shifted ? u32(o[3].imm) : 0;
        if (o[0].sp || o[1].sp || ext >= 8) {
            if (ext && ext < 8) return bad(), true;
            u32 option = ext ? ext - 8 : o[0].x ? 3 : 2;
            if (amt > 4 || (o[0].sp && s) || (o[0].x && o[2].x != ((option & 3) == 3)) || (!o[0].x && o[2].x)) return bad(), true;
            ins(0x0B200000u | sf | u32(sub) << 30 | u32(s) << 29 | rm | option << 13 | amt << 10 | rn << 5 | rd);
            return true;
        }
        if (o[2].x != o[0].x || ext > 2 || amt >= (o[0].x ? 64u : 32u)) return bad(), true;
        ins(0x0B000000u | sf | u32(sub) << 30 | u32(s) << 29 | ext << 22 | rm | amt << 10 | rn << 5 | rd);
        return true;
    }
    bool logical() {
        if (int v = find(name, {"bsl", "bit", "bif"}); v >= 0) {
            if (!is({K::Vec, K::Vec, K::Vec}) || !same(o[0], o[1]) || !same(o[0], o[2]) || o[0].size) return bad(), true;
            return ins(0x2E601C00u + (u32(v) << 22) | vq(o[0]) | o[2].reg << 16 | rdn(o[0], o[1])), true;
        }
        if (o.size() >= 2 && o[0].kind == K::Vec && o[1].kind == K::Imm) return false;
        static constexpr u32 vec_ops[] = {0x0E201C00, 0x0EA01C00, 0x2E201C00, 0, 0x0E601C00, 0x0EE01C00, 0, 0};
        int k = find(name, {"and", "orr", "eor", "ands", "bic", "orn", "eon", "bics"});
        bool tst = name == "tst", mvn = name == "mvn";
        if ((k < 0 && !tst && !mvn) || o.empty()) return false;
        if (o[0].kind == K::Vec) {
            if (mvn && is({K::Vec, K::Vec}) && same(o[0], o[1]) && o[0].size == 0)
                return ins(0x2E205800u | vq(o[0]) | o[1].reg << 5 | o[0].reg), true;
            if (k < 0 || !vec_ops[k] || !is({K::Vec, K::Vec, K::Vec}) || !same(o[0], o[1]) || !same(o[0], o[2]) || o[0].size)
                return bad(), true;
            return ins(vec_ops[k] | vq(o[0]) | o[2].reg << 16 | o[1].reg << 5 | o[0].reg), true;
        }
        if (o[0].kind != K::Gpr) return bad(), true;
        if (tst) k = 3, o.insert(o.begin(), zr(o[0].x));
        if (mvn) k = 5, o.insert(o.begin() + 1, zr(o[0].x));
        if (o.size() < 3 || o.size() > 4 || o[1].kind != K::Gpr || o[1].x != o[0].x || o[1].sp) return bad(), true;
        u32 op = u32(k & 3) << 29, sf = u32(o[0].x) << 31, rn = o[1].reg << 5, rd = o[0].reg;
        if (o[2].kind == K::Imm && o.size() == 3) {
            u64 v = k >= 4 ? ~u64(o[2].imm) : u64(o[2].imm);
            i32 enc = A64::bitmask_imm(v, o[0].x);
            if (enc < 0) return fail("'" + String(o[2].text) + "' is not a logical immediate"), true;
            return ins(0x12000000u | sf | op | u32(enc) << 10 | rn | rd), true;
        }
        bool sh = o.size() == 4;
        if (o[2].kind != K::Gpr || o[2].sp || o[2].x != o[0].x || o[0].sp || (sh && (o[3].kind != K::Shift || o[3].ext > 3)))
            return bad(), true;
        u32 amt = sh ? u32(o[3].imm) : 0;
        if (amt >= (o[0].x ? 64u : 32u)) return bad(), true;
        ins(0x0A000000u | sf | op | (sh ? o[3].ext : 0) << 22 | u32(k >= 4) << 21 | o[2].reg << 16 | amt << 10 | rn | rd);
        return true;
    }
    bool moves() {
        if (name == "mov" || name == "ins") {
            if (is({K::Scalar, K::Elem}) && o[0].size == o[1].size) return ins(0x5E000400u | lane5(o[1]) | rdn(o[0], o[1])), true;
            if (is({K::Gpr, K::Gpr}) && o[0].x == o[1].x) {
                u32 sf = u32(o[0].x) << 31;
                if (o[0].sp || o[1].sp) return ins(0x11000000u | sf | o[1].reg << 5 | o[0].reg), true;
                return ins(0x2A0003E0u | sf | o[1].reg << 16 | o[0].reg), true;
            }
            if (is({K::Gpr, K::Imm})) {
                bool x = o[0].x;
                u32 sf = u32(x) << 31, rd = o[0].reg;
                u64 mask = x ? ~u64{0} : 0xFFFFFFFFu, v = u64(o[1].imm) & mask;
                if (!x && o[1].imm != i64(i32(v)) && o[1].imm != i64(v)) return bad(), true;
                for (bool inv : {false, true})
                    for (u32 hw = 0; hw < (x ? 4u : 2u); ++hw)
                        if (u64 w = inv ? ~v & mask : v; !(w & ~(u64{0xFFFF} << (16 * hw))))
                            return ins((inv ? 0x12800000u : 0x52800000u) | sf | hw << 21 | u32(w >> (16 * hw)) << 5 | rd), true;
                if (i32 enc = A64::bitmask_imm(v, x); enc >= 0) return ins(0x320003E0u | sf | u32(enc) << 10 | rd), true;
                return fail("'" + String(o[1].text) + "' does not fit one 'mov'"), true;
            }
            if (is({K::Vec, K::Vec}) && same(o[0], o[1]) && o[0].size == 0)
                return ins(0x0EA01C00u | vq(o[0]) | o[1].reg << 16 | o[1].reg << 5 | o[0].reg), true;
            if (is({K::Elem, K::Elem}) && o[0].size == o[1].size)
                return ins(0x6E000400u | (u32(o[0].imm) * 2 + 1) << (16 + o[0].size) | u32(o[1].imm) << (11 + o[1].size)
                           | o[1].reg << 5 | o[0].reg), true;
            if (is({K::Elem, K::Gpr}) && o[1].x == (o[0].size == 3))
                return ins(0x4E001C00u | (u32(o[0].imm) * 2 + 1) << (16 + o[0].size) | o[1].reg << 5 | o[0].reg), true;
            if (is({K::Gpr, K::Elem}) && o[1].size >= 2 && o[0].x == (o[1].size == 3))
                return ins(0x0E003C00u | u32(o[0].x) << 30 | (u32(o[1].imm) * 2 + 1) << (16 + o[1].size) | o[1].reg << 5
                           | o[0].reg), true;
            return bad(), true;
        }
        if (int k = find(name, {"movn", "", "movz", "movk"}); k >= 0) {
            bool sh = is({K::Gpr, K::Imm, K::Shift});
            if ((!sh && !is({K::Gpr, K::Imm})) || o[1].imm < 0 || o[1].imm > 0xFFFF) return bad(), true;
            i64 amt = sh ? o[2].imm : 0;
            if (amt & 15 || amt < 0 || amt >= (o[0].x ? 64 : 32) || (sh && o[2].ext)) return bad(), true;
            return ins(0x12800000u | u32(o[0].x) << 31 | u32(k) << 29 | u32(amt / 16) << 21 | u32(o[1].imm) << 5 | o[0].reg), true;
        }
        if (name == "bfc" && is({K::Gpr, K::Imm, K::Imm})) o.insert(o.begin() + 1, zr(o[0].x)), name = "bfi";
        if (int k = find(name, {"sbfiz", "sbfx", "bfi", "bfxil", "ubfiz", "ubfx"}); k >= 0) {
            i64 top = o.empty() || !o[0].x ? 32 : 64;
            if (!is({K::Gpr, K::Gpr, K::Imm, K::Imm}) || o[0].x != o[1].x || o[0].sp || o[1].sp || o[2].imm < 0 || o[3].imm < 1
                || o[2].imm + o[3].imm > top) return bad(), true;
            static constexpr u32 base[] = {0x13000000u, 0x33000000u, 0x53000000u};
            u32 sf = u32(o[0].x), immr = u32(k & 1 ? o[2].imm : (top - o[2].imm) & (top - 1)), imms = u32((k & 1 ? o[2].imm : 0) + o[3].imm - 1);
            return ins(base[k / 2] | sf << 31 | sf << 22 | immr << 16 | imms << 10 | rdn(o[0], o[1])), true;
        }
        if (name == "extr") {
            if (!is({K::Gpr, K::Gpr, K::Gpr, K::Imm}) || o[0].x != o[1].x || o[0].x != o[2].x || o[3].imm < 0 || o[3].imm >= (o[0].x ? 64 : 32))
                return bad(), true;
            u32 sf = u32(o[0].x);
            return ins(0x13800000u | sf << 31 | sf << 22 | o[2].reg << 16 | u32(o[3].imm) << 10 | rdn(o[0], o[1])), true;
        }
        if (int k = find(name, {"ngc", "ngcs"}); k >= 0 && is({K::Gpr, K::Gpr})) o.insert(o.begin() + 1, zr(o[0].x)), name = k ? "sbcs" : "sbc";
        if (int k = find(name, {"neg", "negs"}); k >= 0 && !o.empty() && o[0].kind == K::Gpr) {
            o.insert(o.begin() + 1, zr(o[0].x)), name = k ? "subs" : "sub";
            return add_sub();
        }
        if (int k = find(name, {"adc", "adcs", "sbc", "sbcs"}); k >= 0) {
            if (!is({K::Gpr, K::Gpr, K::Gpr}) || any_of(o, [&](const Op& p) { return p.x != o[0].x || p.sp; })) return bad(), true;
            return ins(0x1A000000u | u32(o[0].x) << 31 | u32(k) << 29 | o[2].reg << 16 | rdn(o[0], o[1])), true;
        }
        if (int k = find(name, {"ccmn", "ccmp"}); k >= 0) {
            int c = o.size() == 4 ? condition(o[3].text) : -1;
            if (c < 0 || o[0].kind != K::Gpr || o[0].sp || o[2].kind != K::Imm || u64(o[2].imm) > 15) return bad(), true;
            bool imm = o[1].kind == K::Imm;
            if (imm ? u64(o[1].imm) > 31 : o[1].kind != K::Gpr || o[1].x != o[0].x || o[1].sp) return bad(), true;
            return ins(0x3A400000u | u32(o[0].x) << 31 | u32(k) << 30 | (imm ? u32(o[1].imm) << 16 | 0x800u : o[1].reg << 16)
                       | u32(c) << 12 | o[0].reg << 5 | u32(o[2].imm)), true;
        }
        if (int k = find(name, {"cset", "csetm", "cinc", "cinv", "cneg"}); k >= 0) {
            bool set = k < 2;
            int c = o.size() == (set ? 2u : 3u) ? condition(o.back().text) : -1;
            if (c < 0 || c > 13 || o[0].kind != K::Gpr || o[0].sp || (!set && (o[1].kind != K::Gpr || o[1].x != o[0].x || o[1].sp))) return bad(), true;
            u32 r = set ? 31 : o[1].reg, inv = k == 1 || k == 3 || k == 4, inc = k == 0 || k == 2 || k == 4;
            return ins(0x1A800000u | u32(o[0].x) << 31 | inv << 30 | r << 16 | u32(c ^ 1) << 12 | inc << 10 | r << 5 | o[0].reg), true;
        }
        if (int k = find(name, {"rbit", "rev16", "rev", "rev32", "clz", "cls"}); k >= 0 && is({K::Gpr, K::Gpr})) {
            bool x = o[0].x;
            if (o[1].x != x || o[0].sp || o[1].sp || (k == 3 && !x)) return bad(), true;
            u32 op = k < 2 ? u32(k) : k == 2 ? (x ? 3 : 2) : k == 3 ? 2 : u32(k);
            return ins(0x5AC00000u | u32(x) << 31 | op << 10 | rdn(o[0], o[1])), true;
        }
        if (int k = find(name, {"udiv", "sdiv", "umulh", "smulh"}); k >= 0) {
            if (!is({K::Gpr, K::Gpr, K::Gpr}) || any_of(o, [&](const Op& p) { return p.x != o[0].x || p.sp; }) || (k > 1 && !o[0].x)) return bad(), true;
            u32 w = o[2].reg << 16 | rdn(o[0], o[1]);
            return ins(k > 1 ? (k == 2 ? 0x9BC07C00u : 0x9B407C00u) | w : 0x1AC00800u | u32(o[0].x) << 31 | u32(k) << 10 | w), true;
        }
        if (int k = find(name, {"smaddl", "smsubl", "umaddl", "umsubl", "smull", "smnegl", "umull", "umnegl"});
            k >= 0 && !o.empty() && o[0].kind == K::Gpr) {
            if (k >= 4 && o.size() == 3) o.push_back(zr(true));
            if (!is({K::Gpr, K::Gpr, K::Gpr, K::Gpr}) || !o[0].x || o[1].x || o[2].x || !o[3].x) return bad(), true;
            return ins(0x9B200000u | u32(k >> 1 & 1) << 23 | o[2].reg << 16 | u32(k & 1) << 15 | o[3].reg << 10 | rdn(o[0], o[1])), true;
        }
        if (name.starts_with("crc32")) {
            bool c = name.substr(5).starts_with('c');
            int sz = find(name.substr(c ? 6 : 5), {"b", "h", "w", "x"});
            if (sz < 0 || !is({K::Gpr, K::Gpr, K::Gpr}) || o[0].x || o[1].x || o[2].x != (sz == 3)) return bad(), true;
            return ins(0x1AC04000u | u32(sz == 3) << 31 | u32(c) << 12 | u32(sz) << 10 | o[2].reg << 16 | rdn(o[0], o[1])), true;
        }
        if (int k = find(name, {"lsl", "lsr", "asr", "ror"}); k >= 0) {
            if (o.size() != 3 || o[0].kind != K::Gpr || o[1].kind != K::Gpr || o[0].x != o[1].x) return bad(), true;
            u32 sf = u32(o[0].x) << 31, top = o[0].x ? 63 : 31, n = u32(o[0].x) << 22, rd = o[1].reg << 5 | o[0].reg;
            if (o[2].kind == K::Gpr && o[2].x == o[0].x)
                return ins(0x1AC02000u | sf | o[2].reg << 16 | u32(k) << 10 | rd), true;
            if (o[2].kind != K::Imm || o[2].imm < 0 || o[2].imm > top) return bad(), true;
            u32 v = u32(o[2].imm);
            if (k == 0) return ins(0x53000000u | sf | n | ((0 - v) & top) << 16 | (top - v) << 10 | rd), true;
            if (k == 3) return ins(0x13800000u | sf | n | o[1].reg << 16 | v << 10 | rd), true;
            return ins((k == 1 ? 0x53000000u : 0x13000000u) | sf | n | v << 16 | top << 10 | rd), true;
        }
        if (int k = find(name, {"sxtb", "sxth", "sxtw", "uxtb", "uxth", "uxtw"}); k >= 0) {
            if (!is({K::Gpr, K::Gpr}) || (k < 5 && o[1].x) || (k % 3 == 2 && !o[0].x)) return bad(), true;
            u32 top = k % 3 == 0 ? 7 : k % 3 == 2 ? 31 : 15, rd = o[1].reg << 5 | o[0].reg;
            return ins((k >= 3 ? 0x53000000u : 0x13000000u) | u32(o[0].x) << 31 | u32(o[0].x) << 22 | top << 10 | rd), true;
        }
        if (int k = find(name, {"madd", "msub", "mul", "mneg"}); k >= 0 && !o.empty() && o[0].kind == K::Gpr) {
            if (k >= 2 && o.size() == 3) o.push_back(zr(o[0].x));
            if (!is({K::Gpr, K::Gpr, K::Gpr, K::Gpr})
                || any_of(o, [&](const Op& p) { return p.x != o[0].x || p.sp; })) return bad(), true;
            return ins(0x1B000000u | u32(o[0].x) << 31 | o[2].reg << 16 | u32(k & 1) << 15 | o[3].reg << 10 | o[1].reg << 5
                       | o[0].reg), true;
        }
        if (int k = find(name, {"csel", "csinc", "csinv", "csneg"}); k >= 0) {
            int c = o.size() == 4 ? condition(o[3].text) : -1;
            if (c < 0 || o[0].kind != K::Gpr || o[1].kind != K::Gpr || o[2].kind != K::Gpr || o[0].x != o[1].x
                || o[0].x != o[2].x) return bad(), true;
            return ins(0x1A800000u | u32(o[0].x) << 31 | u32(k >> 1) << 30 | o[2].reg << 16 | u32(c) << 12 | u32(k & 1) << 10
                       | o[1].reg << 5 | o[0].reg), true;
        }
        return false;
    }
    void by_id(bool call, u32 reg) { // C function pointers are ids: a64_call_by_id tells them from addresses
        ext->push_back({"", reg, u32(out.size()), u32(stmt_no), 'i'});
        ins(call ? 0x94000000u : 0x14000000u);
    }
    bool branches() {
        auto to = [&](const Op& p, char kind, u32 w) {
            if (p.kind != K::Label && p.kind != K::Imm) return bad();
            fixups.push_back({String(p.text), u32(out.size()), stmt_no, kind});
            ins(w);
        };
        if (name == "ret" && o.empty()) return ins(0xD65F03C0u), true;
        if (int k = find(name, {"br", "blr", "ret"}); k >= 0) {
            if (!is({K::Gpr}) || !o[0].x || o[0].sp) return bad(), true;
            if (ext && o[0].reg == 30 && k == 1) ins(0xAA1E03F0u), o[0].reg = 16; // the call changes x30: mov x16, x30
            if (k < 2 && ext && o[0].reg < 30) return by_id(k == 1, o[0].reg), true;
            return ins(0xD61F0000u | u32(k) << 21 | o[0].reg << 5), true;
        }
        if (name == "b" || name == "bl") {
            if (o.size() != 1) return bad(), true;
            return to(o[0], 'j', name == "b" ? 0x14000000u : 0x94000000u), true;
        }
        int c = name.starts_with("b.") ? condition(name.substr(2)) : name.size() == 3 && name[0] == 'b' ? condition(name.substr(1)) : -1;
        if (c >= 0) {
            if (o.size() != 1) return bad(), true;
            return to(o[0], 'c', 0x54000000u | u32(c)), true;
        }
        if (name == "cbz" || name == "cbnz") {
            if (o.size() != 2 || o[0].kind != K::Gpr) return bad(), true;
            return to(o[1], 'c', 0x34000000u | u32(o[0].x) << 31 | u32(name == "cbnz") << 24 | o[0].reg), true;
        }
        if (name == "tbz" || name == "tbnz") {
            if (o.size() != 3 || o[0].kind != K::Gpr || o[1].kind != K::Imm || o[1].imm < 0 || o[1].imm > (o[0].x ? 63 : 31))
                return bad(), true;
            u32 b = u32(o[1].imm);
            return to(o[2], 't', 0x36000000u | (b >> 5) << 31 | u32(name == "tbnz") << 24 | (b & 31) << 19 | o[0].reg), true;
        }
        if (name == "adr" || name == "adrp") {
            if (o.size() != 2 || o[0].kind != K::Gpr || !o[0].x || o[0].sp || o[1].kind != K::Label
                || !symbol(o[1].text, name == "adr" ? 'a' : 'P', (name == "adr" ? 0x10000000u : 0x90000000u) | o[0].reg)) bad();
            return true;
        }
        static constexpr Enc hints[] = {{"nop", 0}, {"yield", 1}, {"wfe", 2}, {"wfi", 3}, {"sev", 4}, {"sevl", 5}, {"dgh", 6},
            {"xpaclri", 7}, {"pacia1716", 8}, {"pacib1716", 10}, {"autia1716", 12}, {"autib1716", 14}, {"esb", 16}, {"csdb", 20},
            {"clrbhb", 22}, {"paciaz", 24}, {"paciasp", 25}, {"pacibz", 26}, {"pacibsp", 27}, {"autiaz", 28}, {"autiasp", 29},
            {"autibz", 30}, {"autibsp", 31}};
        if (const Enc* e = lookup(hints, name); e && o.empty()) return ins(0xD503201Fu | e->bits << 5), true;
        if (name == "hint" && is({K::Imm}) && u64(o[0].imm) < 128) return ins(0xD503201Fu | u32(o[0].imm) << 5), true;
        if (name == "bti") {
            int k = o.empty() ? 0 : find(o[0].text, {"", "c", "j", "jc"});
            return k < 0 || o.size() > 1 ? bad() : ins(0xD503241Fu | u32(k) << 6), true;
        }
        return false;
    }
    bool load_store() {
        if (int k = find(name, {"stnp", "ldnp", "ldpsw"}); k >= 0) {
            const bool sw = k == 2, post = o.size() == 4 && o[3].kind == K::Imm, v = !o.empty() && o[0].kind == K::Scalar;
            if (o.size() < 3 || o.size() != 3u + post || o[0].kind != o[1].kind || o[2].kind != K::Mem || o[2].has_index || !o[2].sym.empty()
                || (!sw && (post || o[2].pre)) || (post && (o[2].pre || o[2].imm)) || (sw && v)) return bad(), true;
            if (v ? o[0].size != o[1].size || o[0].size < 2 : o[0].kind != K::Gpr || o[0].x != o[1].x || o[0].sp || o[1].sp || (sw && !o[0].x))
                return bad(), true;
            u32 scale = v ? o[0].size : sw ? 2 : 2 + u32(o[0].x), opc = v ? o[0].size - 2 : sw ? 1 : u32(o[0].x) << 1;
            i64 off = post ? o[3].imm : o[2].imm;
            if (off & ((1 << scale) - 1) || off < -(i64{64} << scale) || off >= i64{64} << scale) return bad(), true;
            return ins(0x28000000u | opc << 30 | u32(v) << 26 | (!sw ? 0u : post ? 1u : o[2].pre ? 3u : 2u) << 23 | u32(k > 0) << 22
                       | (u32(off >> scale) & 0x7F) << 15 | o[1].reg << 10 | o[2].reg << 5 | o[0].reg), true;
        }
        if (name == "ldp" || name == "stp") {
            bool post = o.size() == 4 && o[3].kind == K::Imm;
            if (o.size() < 3 || (o.size() == 4 && !post) || o.size() > 4 || o[0].kind != o[1].kind || o[2].kind != K::Mem
                || o[2].has_index || !o[2].sym.empty() || (post && (o[2].pre || o[2].imm))) return bad(), true;
            bool v = o[0].kind == K::Scalar;
            if (v ? o[0].size != o[1].size || o[0].size < 2 : o[0].kind != K::Gpr || o[0].x != o[1].x || o[0].sp || o[1].sp)
                return bad(), true;
            u32 scale = v ? o[0].size : 2 + u32(o[0].x), opc = v ? o[0].size - 2 : u32(o[0].x) << 1;
            i64 off = post ? o[3].imm : o[2].imm;
            if (off & ((1 << scale) - 1) || off < -(i64{64} << scale) || off >= i64{64} << scale) return bad(), true;
            return ins(0x28000000u | opc << 30 | u32(v) << 26 | (post ? 1u : o[2].pre ? 3u : 2u) << 23
                       | u32(name[0] == 'l') << 22 | (u32(off >> scale) & 0x7F) << 15 | o[1].reg << 10 | o[2].reg << 5 | o[0].reg), true;
        }
        if (name == "ldr" && is({K::Scalar, K::Label}) && o[0].size >= 2 && o[1].text[0] != '=') {
            fixups.push_back({String(o[1].text), u32(out.size()), stmt_no, 'c'});
            return ins(0x1C000000u | (o[0].size - 2) << 30 | o[0].reg), true;
        }
        if (name == "ldr" && is({K::Gpr, K::Label}) && !o[0].sp) {
            StringView t = o[1].text;
            i64 v = 0;
            u32 sf = u32(o[0].x) << 31;
            if (t[0] != '=') return fixups.push_back({String(t), u32(out.size()), stmt_no, 'c'}), ins(0x18000000u | sf >> 1 | o[0].reg), true;
            // the address of a symbol: adrp and add, which reach it wherever the program is loaded
            if (!asm_number(t.substr(1), v) && ext && o[0].x)
                return (symbol(t.substr(1), 'P', 0x90000000u | o[0].reg)
                        && symbol(t.substr(1), 'L', 0x91000000u | o[0].reg << 5 | o[0].reg)) || (bad(), true);
            if (!asm_number(t.substr(1), v))
                return fail("'" + String(t) + "': the address of a symbol in a literal is not supported by FTLC "
                            "(use adrp and @PAGEOFF)"), true;
            u64 u = o[0].x ? u64(v) : u32(v);
            for (u32 hw = 0; hw < (o[0].x ? 4u : 2u); ++hw)
                if (!(u & ~(u64{0xFFFF} << (16 * hw))))
                    return ins(0x52800000u | sf | hw << 21 | u32(u >> (16 * hw)) << 5 | o[0].reg), true;
            usize n = n_literals;
            for (const Literal& l : literals) if (l.value == u && l.x == o[0].x) n = l.n;
            if (n == n_literals) literals.push_back({u, o[0].x, n_literals++});
            fixups.push_back({".Lftl_literal" + std::to_string(n), u32(out.size()), stmt_no, 'c'});
            return ins(0x18000000u | sf >> 1 | o[0].reg), true;
        }
        if (name == "prfm" || name == "prfum") {
            StringView p = o.empty() ? StringView() : o[0].text;
            u32 op = 0;
            int kind = p.size() < 5 ? -1 : find(p.substr(0, 3), {"pld", "pli", "pst"}), level = kind < 0 ? -1 : find(p.substr(3, 2), {"l1", "l2", "l3"}),
                keep = kind < 0 ? -1 : find(p.substr(5), {"keep", "strm"});
            if (o.size() != 2 || o[1].kind != K::Mem || o[1].pre || !o[1].sym.empty()) return bad(), true;
            if (o[0].kind == K::Imm && u64(o[0].imm) < 32) op = u32(o[0].imm);
            else if (kind >= 0 && level >= 0 && keep >= 0) op = u32(kind) << 3 | u32(level) << 1 | u32(keep);
            else return bad(), true;
            const Op& m = o[1];
            if (name == "prfum" || (!m.has_index && m.imm < 0)) {
                if (m.has_index || m.imm < -256 || m.imm > 255) return bad(), true;
                return ins(0xF8800000u | (u32(m.imm) & 0x1FF) << 12 | m.reg << 5 | op), true;
            }
            if (m.has_index) {
                if (m.amount && m.imm != 0 && m.imm != 3) return bad(), true;
                return ins(0xF8A00800u | m.index << 16 | (m.ext - 8) << 13 | u32(m.amount && m.imm) << 12 | m.reg << 5 | op), true;
            }
            if (m.imm < 0 || m.imm & 7 || m.imm > 32760) return bad(), true;
            return ins(0xF9800000u | u32(m.imm >> 3) << 10 | m.reg << 5 | op), true;
        }
        // width: the log2 of the bytes, 9 for the register's own; signs: a sign-extending load
        struct Mem { StringView name; u32 width; bool load, signs; };
        static constexpr Mem mems[] = {{"r", 9, false, false}, {"rb", 0, false, false}, {"rh", 1, false, false},
            {"rsb", 0, true, true}, {"rsh", 1, true, true}, {"rsw", 2, true, true}};
        bool load = name.starts_with("ld"), unscaled = false;
        if ((!load && !name.starts_with("st")) || name.size() < 3) return false;
        String rest(name.substr(2));
        if (rest[0] == 'u') unscaled = true, rest.erase(0, 1);
        const Mem* t = nullptr;
        for (const Mem& e : mems) if (e.name == rest && (load || !e.load)) t = &e;
        if (!t) return false;
        bool post = o.size() == 3 && o[2].kind == K::Imm;
        if (o.size() < 2 || (o.size() == 3 && !post) || o.size() > 3 || o[1].kind != K::Mem) return bad(), true;
        const Op &r = o[0], &m = o[1];
        bool v = r.kind == K::Scalar;
        if ((v && t->width != 9) || (!v && (r.kind != K::Gpr || r.sp)) || (post && (unscaled || m.pre || m.has_index || m.imm || !m.sym.empty())))
            return bad(), true;
        if (!v && t->width != 9 && r.x && !t->signs) return bad(), true;
        if (t->width == 2 && !r.x) return bad(), true;
        u32 scale = v ? r.size : t->width == 9 ? 2 + u32(r.x) : t->width;
        u32 opc = t->signs ? (r.x ? 2 : 3) : u32(load) | (scale == 4 ? 2 : 0);
        u32 w = 0x38000000u | (scale & 3) << 30 | u32(v) << 26 | opc << 22 | m.reg << 5 | r.reg;
        if (m.has_index) {
            if (unscaled || (m.amount && m.imm != 0 && m.imm != i64(scale))) return bad(), true;
            return ins(w | 0x00200800u | m.index << 16 | (m.ext - 8) << 13 | u32(m.amount && (m.imm || !scale)) << 12), true;
        }
        if (m.sym.contains("@GOTPAGEOFF") || m.sym.starts_with(":got_lo12:"))
            return (name == "ldr" && !v && r.x && !post && symbol(m.sym, 'L', 0x91000000u | m.reg << 5 | r.reg)) || (bad(), true);
        if (!m.sym.empty()) return (!unscaled && !post && symbol(m.sym, 'L', w | 0x01000000u)) || (bad(), true);
        i64 off = post ? o[2].imm : m.imm;
        if (!unscaled && !post && !m.pre && off >= 0 && !(off & ((1 << scale) - 1)) && off >> scale < 4096)
            return ins(w | 0x01000000u | u32(off >> scale) << 10), true;
        if (off < -256 || off > 255 || (unscaled && m.pre)) return bad(), true;
        return ins(w | (u32(off) & 0x1FF) << 12 | (post ? 0x400u : m.pre ? 0xC00u : 0u)), true;
    }
    bool vector_memory() {
        bool load = name.starts_with("ld"), rep = name.size() == 4 && name[3] == 'r';
        if ((!load && !name.starts_with("st")) || name.size() < 3 || name[2] < '1' || name[2] > '4' || name.size() > (rep ? 4u : 3u)
            || (rep && !load))
            return false;
        u32 n = u32(name[2] - '0');
        bool lanes = !o.empty() && o[0].kind == K::Lanes && !rep;
        if (o.size() < 2 || o.size() > 3 || (o[0].kind != K::List && !lanes) || o[1].kind != K::Mem || o[1].pre || o[1].has_index || o[1].imm
            || !o[1].sym.empty())
            return bad(), true;
        const Op& l = o[0];
        u32 w = l.reg | o[1].reg << 5 | l.size << 10 | vq(l) | u32(load) << 22;
        u32 bytes = l.count * (rep || lanes ? 1u << l.size : l.q ? 16u : 8u);
        if (lanes) {
            if (l.count != n) return bad(), true;
            u32 i = u32(l.imm) << l.size | (l.size == 3 ? 1u : 0u), op = l.size == 0 ? 0 : l.size == 1 ? 2 : 4;
            w = l.reg | o[1].reg << 5 | u32(load) << 22 | 0x0D000000u | (i >> 3) << 30 | (i & 7) << 10
              | (op | u32(n > 2)) << 13 | u32(!(n & 1)) << 21;
        } else if (rep) {
            if (l.count != n) return bad(), true;
            w |= 0x0D00C000u | u32(!(n & 1)) << 21 | u32(n > 2) << 13;
        } else {
            static constexpr u32 multi[] = {7, 10, 6, 2}, inter[] = {0, 8, 4, 0};
            if (n > 1 && (l.count != n || (l.size == 3 && !l.q))) return bad(), true;
            w |= 0x0C000000u | (n == 1 ? multi[l.count - 1] : inter[n - 1]) << 12;
        }
        if (o.size() == 3) {
            if (o[2].kind == K::Imm && o[2].imm != i64(bytes))
                return fail("'" + String(name) + "' of these registers steps by " + std::to_string(bytes)), true;
            if (o[2].kind != K::Imm && (o[2].kind != K::Gpr || !o[2].x || o[2].reg == 31)) return bad(), true;
            w |= 1u << 23 | (o[2].kind == K::Imm ? 31u : o[2].reg) << 16;
        }
        return ins(w), true;
    }
    // Encodings by family. `bits` has the size field and Q clear; `max` is the log2 of the widest element.
    struct Enc { StringView name; u32 bits; u32 max = 3, min = 0; };
    template <usize N>
    static const Enc* lookup(const Enc (&t)[N], StringView n) {
        for (const Enc& e : t) if (e.name == n) return &e;
        return nullptr;
    }
    static constexpr u32 size_2h = 5;               // of the arrangement .2h, which only a few instructions take
    static constexpr u32 scalar_bits = 0x50000000u; // a vector instruction's scalar form
    static u32 rdn(const Op& d, const Op& n) { return n.reg << 5 | d.reg; }
    static bool fp_vec(const Op& a) { return a.size == 1 || a.size == 2 || (a.size == 3 && a.q); }
    static bool fp_sca(const Op& a) { return a.kind == K::Scalar && a.size >= 1 && a.size <= 3; }
    static u32 ftype(u32 size) { return size == 1 ? 3u << 22 : (size - 2) << 22; }
    // The size bits of a floating-point vector instruction, given its form for .2s; halves have forms of their own.
    static u32 fp_three(u32 bits, u32 size) { return size == 1 ? (bits & ~0x0020C000u) | 0x00400000u : bits | (size - 2) << 22; }
    static u32 fp_two(u32 bits, u32 size) { return size == 1 ? bits | 0x00580000u : bits | (size - 2) << 22; }
    static u32 fp_lane(u32 bits, u32 size) { return size == 1 ? bits & ~0x00800000u : bits | (size - 2) << 22; }
    static bool wider(const Op& w, const Op& n) { return w.q && w.size == n.size + 1; }
    static u32 lane5(const Op& e) { return (u32(e.imm) * 2 + 1) << (16 + e.size); }
    // The Rm and index fields of a `v.h[i]`, `v.s[i]` or `v.d[i]` multiplier.
    static bool by_lane(const Op& e, u32& bits) {
        u32 i = u32(e.imm);
        if (e.size == 1) return bits = (i & 1) << 20 | (i >> 1 & 1) << 21 | (i >> 2) << 11 | e.reg << 16, e.reg < 16;
        bits = e.reg << 16 | (e.size == 2 ? (i & 1) << 21 | (i >> 1) << 11 : i << 11);
        return e.size == 2 || e.size == 3;
    }
    bool three_same() {
        static constexpr Enc t[] = {
            {"shadd", 0x0E200400, 2}, {"uhadd", 0x2E200400, 2}, {"sqadd", 0x0E200C00}, {"uqadd", 0x2E200C00},
            {"srhadd", 0x0E201400, 2}, {"urhadd", 0x2E201400, 2}, {"shsub", 0x0E202400, 2}, {"uhsub", 0x2E202400, 2},
            {"sqsub", 0x0E202C00}, {"uqsub", 0x2E202C00}, {"cmgt", 0x0E203400}, {"cmhi", 0x2E203400},
            {"cmge", 0x0E203C00}, {"cmhs", 0x2E203C00}, {"sshl", 0x0E204400}, {"ushl", 0x2E204400},
            {"sqshl", 0x0E204C00}, {"uqshl", 0x2E204C00}, {"srshl", 0x0E205400}, {"urshl", 0x2E205400},
            {"sqrshl", 0x0E205C00}, {"uqrshl", 0x2E205C00}, {"smax", 0x0E206400, 2}, {"umax", 0x2E206400, 2},
            {"smin", 0x0E206C00, 2}, {"umin", 0x2E206C00, 2}, {"sabd", 0x0E207400, 2}, {"uabd", 0x2E207400, 2},
            {"saba", 0x0E207C00, 2}, {"uaba", 0x2E207C00, 2}, {"add", 0x0E208400}, {"sub", 0x2E208400},
            {"cmtst", 0x0E208C00}, {"cmeq", 0x2E208C00}, {"mla", 0x0E209400, 2}, {"mls", 0x2E209400, 2},
            {"mul", 0x0E209C00, 2}, {"pmul", 0x2E209C00, 0}, {"smaxp", 0x0E20A400, 2}, {"umaxp", 0x2E20A400, 2},
            {"sminp", 0x0E20AC00, 2}, {"uminp", 0x2E20AC00, 2}, {"sqdmulh", 0x0E20B400, 2, 1},
            {"sqrdmulh", 0x2E20B400, 2, 1}, {"addp", 0x0E20BC00}, {"zip1", 0x0E003800}, {"zip2", 0x0E007800},
            {"uzp1", 0x0E001800}, {"uzp2", 0x0E005800}, {"trn1", 0x0E002800}, {"trn2", 0x0E006800}};
        const Enc* e = lookup(t, name);
        static constexpr StringView swapped[][2] = {{"cmlt", "cmgt"}, {"cmle", "cmge"}, {"cmlo", "cmhi"}, {"cmls", "cmhs"}};
        if (o.size() != 3 || o[1].kind != o[0].kind || o[2].kind != o[0].kind) return false;
        for (auto& [a, b] : swapped)
            if (name == a) e = lookup(t, b), std::swap(o[1], o[2]);
        if (!e || o[0].size > e->max || o[0].size < e->min || !same(o[0], o[1]) || !same(o[0], o[2])) return false;
        u32 w = e->bits | o[0].size << 22 | o[2].reg << 16 | rdn(o[0], o[1]);
        if (o[0].kind == K::Vec && (o[0].size < 3 || o[0].q)) return ins(w | vq(o[0])), true;
        bool sat = find(name, {"sqadd", "uqadd", "sqsub", "uqsub", "sqshl", "uqshl", "sqrshl", "uqrshl", "sqdmulh", "sqrdmulh"}) >= 0;
        if (o[0].kind != K::Scalar || !(sat || (o[0].size == 3 && e->max == 3 && e->bits & 0x00200000 && name != "addp"))) return false;
        return ins(w | scalar_bits), true;
    }
    bool two_misc() {
        static constexpr Enc same_size[] = {
            {"abs", 0x0E20B800}, {"neg", 0x2E20B800}, {"sqabs", 0x0E207800}, {"sqneg", 0x2E207800}, {"suqadd", 0x0E203800},
            {"usqadd", 0x2E203800}, {"cls", 0x0E204800, 2}, {"clz", 0x2E204800, 2}, {"cnt", 0x0E205800, 0}, {"not", 0x2E205800, 0},
            {"mvn", 0x2E205800, 0}, {"rbit", 0x2E605800, 0}, {"rev64", 0x0E200800, 2}, {"rev32", 0x2E200800, 1}, {"rev16", 0x0E201800, 0}};
        static constexpr Enc zero[] = {{"cmgt", 0x0E208800}, {"cmge", 0x2E208800}, {"cmeq", 0x0E209800}, {"cmle", 0x2E209800},
            {"cmlt", 0x0E20A800}};
        static constexpr Enc fp_zero[] = {{"fcmgt", 0x0EA0C800}, {"fcmge", 0x2EA0C800}, {"fcmeq", 0x0EA0D800}, {"fcmle", 0x2EA0D800},
            {"fcmlt", 0x0EA0E800}};
        static constexpr Enc pair_long[] = {{"saddlp", 0x0E202800}, {"uaddlp", 0x2E202800}, {"sadalp", 0x0E206800}, {"uadalp", 0x2E206800}};
        static constexpr Enc narrow[] = {{"xtn", 0x0E212800}, {"sqxtn", 0x0E214800}, {"uqxtn", 0x2E214800}, {"sqxtun", 0x2E212800}};
        static constexpr Enc across[] = {{"addv", 0x0E31B800}, {"smaxv", 0x0E30A800}, {"umaxv", 0x2E30A800}, {"sminv", 0x0E31A800},
            {"uminv", 0x2E31A800}, {"saddlv", 0x0E303800}, {"uaddlv", 0x2E303800}};
        static constexpr Enc fp_across[] = {{"fmaxv", 0x2E30F800}, {"fminv", 0x2EB0F800}, {"fmaxnmv", 0x2E30C800}, {"fminnmv", 0x2EB0C800}};
        static constexpr Enc fp[] = {{"fabs", 0x0EA0F800}, {"fneg", 0x2EA0F800}, {"fsqrt", 0x2EA1F800}, {"frintn", 0x0E218800},
            {"frintm", 0x0E219800}, {"frintp", 0x0EA18800}, {"frintz", 0x0EA19800}, {"frinta", 0x2E218800}, {"frintx", 0x2E219800},
            {"frinti", 0x2EA19800}, {"fcvtns", 0x0E21A800}, {"fcvtnu", 0x2E21A800}, {"fcvtms", 0x0E21B800}, {"fcvtmu", 0x2E21B800},
            {"fcvtas", 0x0E21C800}, {"fcvtau", 0x2E21C800}, {"fcvtps", 0x0EA1A800}, {"fcvtpu", 0x2EA1A800}, {"fcvtzs", 0x0EA1B800},
            {"fcvtzu", 0x2EA1B800}, {"scvtf", 0x0E21D800}, {"ucvtf", 0x2E21D800}, {"frecpe", 0x0EA1D800}, {"frsqrte", 0x2EA1D800}};
        if (o.size() < 2) return false;
        const Op &d = o[0], &n = o[1];
        u32 w = rdn(d, n);
        if (is({K::Vec, K::Vec})) {
            bool full = d.size < 3 || d.q;
            if (const Enc* e = lookup(same_size, name); e && same(d, n) && d.size <= e->max && full)
                return ins(e->bits | vq(d) | d.size << 22 | w), true;
            if (const Enc* e = lookup(pair_long, name); e && d.size == n.size + 1 && d.q == n.q && n.size < 3)
                return ins(e->bits | vq(d) | n.size << 22 | w), true;
            if (const Enc* e = lookup(fp, name); e && same(d, n) && fp_vec(d))
                return ins(fp_two(e->bits, d.size) | vq(d) | w), true;
            bool two = name.ends_with('2');
            StringView base = two ? name.substr(0, name.size() - 1) : name;
            if (const Enc* e = lookup(narrow, base); e && wider(n, d) && d.q == two && d.size < 3)
                return ins(e->bits | vq(d) | d.size << 22 | w), true;
            if (base == "fcvtl" && wider(d, n) && n.q == two && (n.size == 1 || n.size == 2))
                return ins(0x0E217800u | vq(n) | (n.size - 1) << 22 | w), true;
            if (base == "fcvtn" && wider(n, d) && d.q == two && (d.size == 1 || d.size == 2))
                return ins(0x0E216800u | vq(d) | (d.size - 1) << 22 | w), true;
            if (int k = find(name, {"aese", "aesd", "aesmc", "aesimc"}); k >= 0 && same(d, n) && d.q && d.size == 0)
                return ins(0x4E284800u | u32(k) << 12 | w), true;
            return false;
        }
        if (is({K::Scalar, K::Scalar})) {
            if (const Enc* e = lookup(same_size, name); e && d.size == n.size && d.size < 4
                && (find(name, {"sqabs", "sqneg", "suqadd", "usqadd"}) >= 0 || (d.size == 3 && (name == "abs" || name == "neg"))))
                return ins(e->bits | scalar_bits | d.size << 22 | w), true;
            if (const Enc* e = lookup(narrow, name); e && name != "xtn" && n.size == d.size + 1 && d.size < 3)
                return ins(e->bits | scalar_bits | d.size << 22 | w), true;
            if (const Enc* e = lookup(fp, name); e && d.size == n.size && fp_sca(d)
                && (name.starts_with("fcvt") || name.ends_with("cvtf") || name == "frecpe" || name == "frsqrte"))
                return ins(fp_two(e->bits, d.size) | scalar_bits | w), true;
            if (name == "frecpx" && d.size == n.size && fp_sca(d)) return ins(fp_two(0x5EA1F800u, d.size) | w), true;
            if (name == "fcvtxn" && d.size == 2 && n.size == 3) return ins(0x7E616800u | w), true;
            return false;
        }
        if (is({K::Scalar, K::Vec})) {
            bool wide = name.ends_with("lv");
            if (const Enc* e = lookup(across, name); e && d.size == n.size + wide && (n.size < 2 || (n.size == 2 && n.q)))
                return ins(e->bits | vq(n) | n.size << 22 | w), true;
            if (const Enc* e = lookup(fp_across, name); e && d.size == 2 && n.size == 2 && n.q)
                return ins(e->bits | vq(n) | w), true;
            if (const Enc* e = lookup(fp_across, name); e && d.size == 1 && n.size == 1)
                return ins((e->bits & ~0x20000000u) | vq(n) | w), true;
            if (name == "addp" && d.size == 3 && n.size == 3 && n.q) return ins(0x5EF1B800u | w), true;
            static constexpr Enc pair[] = {{"faddp", 0x7E30D800}, {"fmaxp", 0x7E30F800}, {"fminp", 0x7EB0F800}, {"fmaxnmp", 0x7E30C800},
                {"fminnmp", 0x7EB0C800}};
            if (const Enc* e = lookup(pair, name); e && d.size == n.size && (d.size == 2 ? !n.q : d.size == 3 && n.q))
                return ins(e->bits | (d.size - 2) << 22 | w), true;
            if (const Enc* e = lookup(pair, name); e && d.size == 1 && n.size == size_2h) return ins((e->bits & ~0x20000000u) | w), true;
            return false;
        }
        bool z = o.size() == 3 && ((o[2].kind == K::Imm && o[2].imm == 0) || (o[2].kind == K::Fp && o[2].fp == 0));
        if (z && d.kind == n.kind && same(d, n) && (d.kind == K::Vec || d.kind == K::Scalar)) {
            bool vec = d.kind == K::Vec;
            u32 form = vec ? vq(d) : scalar_bits;
            if (const Enc* e = lookup(zero, name); e && o[2].kind == K::Imm && (vec ? d.size < 3 || d.q : d.size == 3))
                return ins(e->bits | form | d.size << 22 | w), true;
            if (const Enc* e = lookup(fp_zero, name); e && (vec ? fp_vec(d) : fp_sca(d)))
                return ins(fp_two(e->bits, d.size) | form | w), true;
        }
        return false;
    }
    // Vd wide, Vn and Vm narrow (long), Vm narrow (wide) or Vd narrow (high narrow); `2` takes or makes the high half.
    bool three_long() {
        static constexpr Enc longs[] = {{"saddl", 0x0E200000}, {"uaddl", 0x2E200000}, {"ssubl", 0x0E202000}, {"usubl", 0x2E202000},
            {"sabal", 0x0E205000}, {"uabal", 0x2E205000}, {"sabdl", 0x0E207000}, {"uabdl", 0x2E207000}, {"smlal", 0x0E208000},
            {"umlal", 0x2E208000}, {"sqdmlal", 0x0E209000, 2, 1}, {"smlsl", 0x0E20A000}, {"umlsl", 0x2E20A000},
            {"sqdmlsl", 0x0E20B000, 2, 1}, {"smull", 0x0E20C000}, {"umull", 0x2E20C000}, {"sqdmull", 0x0E20D000, 2, 1}};
        static constexpr Enc wides[] = {{"saddw", 0x0E201000}, {"uaddw", 0x2E201000}, {"ssubw", 0x0E203000}, {"usubw", 0x2E203000}};
        static constexpr Enc highs[] = {{"addhn", 0x0E204000}, {"raddhn", 0x2E204000}, {"subhn", 0x0E206000}, {"rsubhn", 0x2E206000}};
        static constexpr Enc lanes[] = {{"smlal", 0x0F002000}, {"umlal", 0x2F002000}, {"sqdmlal", 0x0F003000}, {"smlsl", 0x0F006000},
            {"umlsl", 0x2F006000}, {"sqdmlsl", 0x0F007000}, {"smull", 0x0F00A000}, {"umull", 0x2F00A000}, {"sqdmull", 0x0F00B000}};
        if (o.size() != 3 || o[0].kind != K::Vec || o[1].kind != K::Vec) return false;
        bool two = name.ends_with('2');
        StringView base = two ? name.substr(0, name.size() - 1) : name;
        const Op &d = o[0], &n = o[1], &m = o[2];
        u32 w = m.reg << 16 | rdn(d, n);
        if (m.kind == K::Vec) {
            if (const Enc* e = lookup(longs, base); e && wider(d, n) && same(n, m) && n.q == two && n.size < 3 && n.size >= e->min)
                return ins(e->bits | vq(n) | n.size << 22 | w), true;
            if (const Enc* e = lookup(wides, base); e && same(d, n) && wider(d, m) && m.q == two && m.size < 3)
                return ins(e->bits | vq(m) | m.size << 22 | w), true;
            if (const Enc* e = lookup(highs, base); e && same(n, m) && wider(n, d) && d.q == two && d.size < 3)
                return ins(e->bits | vq(d) | d.size << 22 | w), true;
            if (base == "pmull" && same(n, m) && n.q == two && d.q && (n.size == 0 ? d.size == 1 : n.size == 3 && d.size == 4))
                return ins(0x0E20E000u | vq(n) | n.size << 22 | w), true;
            return false;
        }
        u32 at = 0;
        if (const Enc* e = lookup(lanes, base); e && m.kind == K::Elem && wider(d, n) && n.q == two && m.size == n.size
            && (n.size == 1 || n.size == 2) && by_lane(m, at))
            return ins(e->bits | vq(n) | n.size << 22 | at | rdn(d, n)), true;
        return false;
    }
    bool by_element() {
        static constexpr Enc t[] = {{"mla", 0x2F000000}, {"mls", 0x2F004000}, {"mul", 0x0F008000}, {"sqdmulh", 0x0F00C000},
            {"sqrdmulh", 0x0F00D000}};
        static constexpr Enc fp[] = {{"fmla", 0x0F801000}, {"fmls", 0x0F805000}, {"fmul", 0x0F809000}, {"fmulx", 0x2F809000}};
        if (o.size() != 3 || o[2].kind != K::Elem || o[0].kind != o[1].kind || !same(o[0], o[1])) return false;
        bool vec = o[0].kind == K::Vec;
        u32 at = 0;
        if ((!vec && o[0].kind != K::Scalar) || o[2].size != o[0].size || !by_lane(o[2], at)) return false;
        u32 w = at | rdn(o[0], o[1]) | (vec ? vq(o[0]) : scalar_bits);
        if (const Enc* e = lookup(t, name); e && o[0].size < 3 && (vec || name.starts_with("sq")))
            return ins(e->bits | o[0].size << 22 | w), true;
        if (const Enc* e = lookup(fp, name); e && (vec ? fp_vec(o[0]) : fp_sca(o[0])))
            return ins(fp_lane(e->bits, o[0].size) | w), true;
        return false;
    }
    bool dot() {
        static constexpr Enc t[] = {{"sdot", 0x0E809400}, {"udot", 0x2E809400}, {"usdot", 0x0E809C00}};
        static constexpr Enc lanes[] = {{"sdot", 0x0F80E000}, {"udot", 0x2F80E000}, {"usdot", 0x0F80F000}, {"sudot", 0x0F00F000}};
        if (o.size() != 3 || o[0].kind != K::Vec || o[1].kind != K::Vec || o[0].size != 2 || o[1].size || o[1].q != o[0].q) return false;
        u32 at = 0;
        if (const Enc* e = lookup(t, name); e && o[2].kind == K::Vec && same(o[1], o[2]))
            return ins(e->bits | vq(o[0]) | o[2].reg << 16 | rdn(o[0], o[1])), true;
        if (const Enc* e = lookup(lanes, name); e && o[2].kind == K::Elem && o[2].size == 2 && by_lane(o[2], at))
            return ins(e->bits | vq(o[0]) | at | rdn(o[0], o[1])), true;
        return false;
    }
    bool shift_immediate() {
        static constexpr Enc right[] = {{"sshr", 0x0F000400}, {"ushr", 0x2F000400}, {"ssra", 0x0F001400}, {"usra", 0x2F001400},
            {"srshr", 0x0F002400}, {"urshr", 0x2F002400}, {"srsra", 0x0F003400}, {"ursra", 0x2F003400}, {"sri", 0x2F004400}};
        static constexpr Enc left[] = {{"shl", 0x0F005400}, {"sli", 0x2F005400}, {"sqshl", 0x0F007400}, {"uqshl", 0x2F007400},
            {"sqshlu", 0x2F006400}};
        static constexpr Enc narrow[] = {{"shrn", 0x0F008400}, {"rshrn", 0x0F008C00}, {"sqshrn", 0x0F009400}, {"sqrshrn", 0x0F009C00},
            {"sqshrun", 0x2F008400}, {"sqrshrun", 0x2F008C00}, {"uqshrn", 0x2F009400}, {"uqrshrn", 0x2F009C00}};
        static constexpr Enc fixed[] = {{"scvtf", 0x0F00E400}, {"ucvtf", 0x2F00E400}, {"fcvtzs", 0x0F00FC00}, {"fcvtzu", 0x2F00FC00}};
        bool two = name.ends_with('2');
        StringView base = two ? name.substr(0, name.size() - 1) : name;
        if (int k = find(base, {"sxtl", "uxtl"}); k >= 0 && is({K::Vec, K::Vec}) && wider(o[0], o[1]) && o[1].q == two && o[1].size < 3)
            return ins((k ? 0x2F00A400u : 0x0F00A400u) | vq(o[1]) | (8u << o[1].size) << 16 | rdn(o[0], o[1])), true;
        if (o.size() != 3 || o[2].kind != K::Imm || o[0].kind != o[1].kind) return false;
        const Op &d = o[0], &n = o[1];
        bool vec = d.kind == K::Vec, sat = name.starts_with("sq") || name.starts_with("uq");
        if (!vec && d.kind != K::Scalar) return false;
        i64 v = o[2].imm, bits = 8 << d.size;
        u32 w = rdn(d, n) | (vec ? 0 : scalar_bits);
        auto put = [&](u32 e, i64 immhb, u32 q) { return ins(e | q | u32(immhb) << 16 | w), true; };
        if (same(d, n) && d.size < 4 && (vec ? d.size < 3 || d.q : d.size == 3 || sat)) {
            if (const Enc* e = lookup(right, name); e && v >= 1 && v <= bits) return put(e->bits, 2 * bits - v, vec ? vq(d) : 0);
            if (const Enc* e = lookup(left, name); e && v >= 0 && v < bits) return put(e->bits, bits + v, vec ? vq(d) : 0);
        }
        if (const Enc* e = lookup(fixed, name); e && same(d, n) && (vec ? fp_vec(d) : fp_sca(d)) && v >= 1 && v <= bits)
            return put(e->bits, 2 * bits - v, vec ? vq(d) : 0);
        if (const Enc* e = lookup(narrow, base); e && d.size < 3 && v >= 1 && v <= bits
            && (vec ? wider(n, d) && d.q == two : sat && !two && n.size == d.size + 1))
            return put(e->bits, 2 * bits - v, vec ? vq(d) : 0);
        i64 from = 8 << n.size;
        if (int k = find(base, {"sshll", "ushll"}); k >= 0 && vec && wider(d, n) && n.q == two && n.size < 3 && v >= 0 && v < from)
            return put(k ? 0x2F00A400u : 0x0F00A400u, from + v, vq(n));
        if (base == "shll" && vec && wider(d, n) && n.q == two && n.size < 3 && v == from)
            return ins(0x2E213800u | vq(n) | n.size << 22 | w), true;
        return false;
    }
    static i32 fp_imm8(f64 x) { // the 8-bit form: +-(16..31)/16 * 2^(-3..4)
        for (u32 v = 0; v < 256; ++v) {
            i32 e = i32((v >> 4 & 3) | (v & 0x40 ? 0u : 4u)) - 3;
            f64 m = f64(16 + (v & 15)) / 16;
            for (; e > 0; --e) m *= 2;
            for (; e < 0; ++e) m /= 2;
            if ((v & 0x80 ? -m : m) == x) return i32(v);
        }
        return -1;
    }
    bool vector_immediate() {
        static constexpr StringView names[] = {"movi", "mvni", "orr", "bic"};
        int k = find(name, {names[0], names[1], names[2], names[3]});
        if (k < 0 || o.size() < 2 || o[1].kind != K::Imm || o.size() > 3) return false;
        const Op& d = o[0];
        bool sh = o.size() == 3, d64 = d.kind == K::Scalar && d.size == 3;
        if ((d.kind != K::Vec && !d64) || (sh && (o[2].kind != K::Shift || (o[2].ext != 0 && o[2].ext != 4)))) return bad(), true;
        u64 v = u64(o[1].imm);
        i64 amt = sh ? o[2].imm : 0;
        bool msl = sh && o[2].ext == 4;
        u32 b = u32(v & 0xFF), cmode = 0, op = k == 1 || k == 3;
        if (d.size == 3) {
            if (k || sh || (!d.q && !d64)) return bad(), true;
            b = 0, cmode = 14, op = 1;
            for (u32 j = 0; j < 8; ++j) {
                u32 byte = u32(v >> (8 * j)) & 0xFF;
                if (byte && byte != 0xFF) return bad(), true;
                b |= (byte & 1) << j;
            }
        } else {
            i64 bits = 8 << d.size;
            if (!sh && d.size && v > 0xFF && (v & (v - 1)) != v) // `#0x4000` for `#0x40, lsl #8`
                while (v > 0xFF && !(v & 0xFF)) v >>= 8, amt += 8;
            b = u32(v & 0xFF);
            if ((v > 0xFF && !(d.size == 0 && i64(v) >= -128 && i64(v) < 0)) || amt & 7 || amt < 0 || amt >= bits
                || (d.size == 0 && k)) return bad(), true;
            if (msl && (d.size != 2 || k > 1 || (amt != 8 && amt != 16))) return bad(), true;
            cmode = msl ? 12 | u32(amt == 16) : d.size == 0 ? 14 : (d.size == 1 ? 8 : 0) | u32(amt / 8) << 1;
            cmode |= k >= 2;
        }
        return ins(0x0F000400u | (d64 ? 0 : vq(d)) | op << 29 | (b >> 5) << 16 | cmode << 12 | (b & 31) << 5 | d.reg), true;
    }
    bool floats() {
        static constexpr Enc vec[] = {{"fadd", 0x0E20D400}, {"fsub", 0x0EA0D400}, {"fmul", 0x2E20DC00}, {"fdiv", 0x2E20FC00},
            {"fmla", 0x0E20CC00}, {"fmls", 0x0EA0CC00}, {"faddp", 0x2E20D400}, {"fmax", 0x0E20F400}, {"fmin", 0x0EA0F400},
            {"fmaxnm", 0x0E20C400}, {"fminnm", 0x0EA0C400}, {"fmaxp", 0x2E20F400}, {"fminp", 0x2EA0F400}, {"fmaxnmp", 0x2E20C400},
            {"fminnmp", 0x2EA0C400}, {"fabd", 0x2EA0D400}, {"fmulx", 0x0E20DC00}, {"fcmeq", 0x0E20E400}, {"fcmge", 0x2E20E400},
            {"fcmgt", 0x2EA0E400}, {"facge", 0x2E20EC00}, {"facgt", 0x2EA0EC00}, {"frecps", 0x0E20FC00}, {"frsqrts", 0x0EA0FC00}};
        static constexpr Enc sca[] = {{"fmul", 0x1E200800}, {"fdiv", 0x1E201800}, {"fadd", 0x1E202800}, {"fsub", 0x1E203800},
            {"fmax", 0x1E204800}, {"fmin", 0x1E205800}, {"fmaxnm", 0x1E206800}, {"fminnm", 0x1E207800}, {"fnmul", 0x1E208800}};
        static constexpr Enc one[] = {{"fmov", 0x1E204000}, {"fabs", 0x1E20C000}, {"fneg", 0x1E214000}, {"fsqrt", 0x1E21C000},
            {"frintn", 0x1E244000}, {"frintp", 0x1E24C000}, {"frintm", 0x1E254000}, {"frintz", 0x1E25C000}, {"frinta", 0x1E264000},
            {"frintx", 0x1E274000}, {"frinti", 0x1E27C000}};
        static constexpr Enc to_int[] = {{"fcvtns", 0x1E200000}, {"fcvtnu", 0x1E210000}, {"fcvtas", 0x1E240000}, {"fcvtau", 0x1E250000},
            {"fcvtps", 0x1E280000}, {"fcvtpu", 0x1E290000}, {"fcvtms", 0x1E300000}, {"fcvtmu", 0x1E310000}, {"fcvtzs", 0x1E380000},
            {"fcvtzu", 0x1E390000}};
        if (o.empty()) return false;
        const Op& d = o[0];
        auto sd = [](const Op& a) { return fp_sca(a); };
        u32 ty = sd(d) ? ftype(d.size) : 0;
        if (is({K::Vec, K::Vec, K::Vec}) && same(d, o[1]) && same(d, o[2]) && fp_vec(d))
            if (const Enc* e = lookup(vec, name))
                return ins(fp_three(e->bits, d.size) | vq(d) | o[2].reg << 16 | rdn(d, o[1])), true;
        if (is({K::Scalar, K::Scalar, K::Scalar}) && sd(d) && same(d, o[1]) && same(d, o[2])) {
            if (const Enc* e = lookup(sca, name)) return ins(e->bits | ty | o[2].reg << 16 | rdn(d, o[1])), true;
            if (const Enc* e = lookup(vec, name); e && find(name, {"fabd", "fmulx", "fcmeq", "fcmge", "fcmgt", "facge", "facgt", "frecps", "frsqrts"}) >= 0)
                return ins(fp_three(e->bits, d.size) | scalar_bits | o[2].reg << 16 | rdn(d, o[1])), true;
        }
        if (int k = find(name, {"fmadd", "fmsub", "fnmadd", "fnmsub"}); k >= 0) {
            if (!is({K::Scalar, K::Scalar, K::Scalar, K::Scalar}) || !sd(d) || any_of(o, [&](const Op& p) { return p.size != d.size; })) return bad(), true;
            return ins(0x1F000000u | ty | u32(k >> 1) << 21 | o[2].reg << 16 | u32(k & 1) << 15 | o[3].reg << 10 | rdn(d, o[1])), true;
        }
        if (is({K::Scalar, K::Scalar})) {
            if (const Enc* e = lookup(one, name); e && sd(d) && same(d, o[1])) return ins(e->bits | ty | rdn(d, o[1])), true;
            if (name == "fcvt" && d.size != o[1].size && d.size >= 1 && d.size <= 3 && o[1].size >= 1 && o[1].size <= 3) {
                static constexpr u32 code[] = {0, 3, 0, 1};
                return ins(0x1E224000u | code[o[1].size] << 22 | code[d.size] << 15 | rdn(d, o[1])), true;
            }
        }
        if (int k = find(name, {"fcmp", "fcmpe"}); k >= 0 && o.size() == 2 && sd(d)) {
            u32 w = 0x1E202000u | ty | d.reg << 5 | u32(k) << 4;
            if (sd(o[1]) && same(d, o[1])) return ins(w | o[1].reg << 16), true;
            if ((o[1].kind == K::Fp && o[1].fp == 0) || (o[1].kind == K::Imm && !o[1].imm)) return ins(w | 8), true;
            return bad(), true;
        }
        if (int k = find(name, {"fccmp", "fccmpe"}); k >= 0) {
            if (o.size() != 4 || !sd(d) || !sd(o[1]) || !same(d, o[1]) || o[2].kind != K::Imm || u64(o[2].imm) > 15 || condition(o[3].text) < 0)
                return bad(), true;
            return ins(0x1E200400u | ty | o[1].reg << 16 | u32(condition(o[3].text)) << 12 | d.reg << 5 | u32(k) << 4 | u32(o[2].imm)), true;
        }
        if (name == "fcsel" && o.size() == 4 && sd(d) && sd(o[1]) && sd(o[2]) && same(d, o[1]) && same(d, o[2]) && condition(o[3].text) >= 0)
            return ins(0x1E200C00u | ty | o[2].reg << 16 | u32(condition(o[3].text)) << 12 | rdn(d, o[1])), true;
        if (name == "fmov") {
            if (is({K::Scalar, K::Gpr}) && sd(d) && (d.size == 1 || o[1].x == (d.size == 3)) && !o[1].sp)
                return ins(0x1E270000u | u32(o[1].x) << 31 | ty | rdn(d, o[1])), true;
            if (is({K::Gpr, K::Scalar}) && sd(o[1]) && (o[1].size == 1 || d.x == (o[1].size == 3)) && !d.sp)
                return ins(0x1E260000u | u32(d.x) << 31 | ftype(o[1].size) | rdn(d, o[1])), true;
            if (is({K::Elem, K::Gpr}) && d.size == 3 && d.imm == 1 && o[1].x) return ins(0x9EAF0000u | rdn(d, o[1])), true;
            if (is({K::Gpr, K::Elem}) && o[1].size == 3 && o[1].imm == 1 && d.x) return ins(0x9EAE0000u | rdn(d, o[1])), true;
            if (o.size() == 2 && (o[1].kind == K::Fp || o[1].kind == K::Imm)) {
                i32 v = fp_imm8(o[1].kind == K::Fp ? o[1].fp : f64(o[1].imm));
                if (v < 0) return bad(), true;
                if (sd(d)) return ins(0x1E201000u | ty | u32(v) << 13 | d.reg), true;
                if (d.kind == K::Vec && fp_vec(d))
                    return ins(0x0F00F400u | vq(d) | u32(d.size == 3) << 29 | u32(d.size == 1) << 11 | (u32(v) >> 5) << 16 | (u32(v) & 31) << 5 | d.reg), true;
            }
            return bad(), true;
        }
        if (int k = find(name, {"scvtf", "ucvtf"}); k >= 0 && o.size() >= 2 && sd(d) && o[1].kind == K::Gpr && !o[1].sp) {
            if (o.size() == 2) return ins(0x1E220000u | u32(o[1].x) << 31 | ty | u32(k) << 16 | rdn(d, o[1])), true;
            if (o.size() == 3 && o[2].kind == K::Imm && o[2].imm >= 1 && o[2].imm <= (o[1].x ? 64 : 32))
                return ins(0x1E020000u | u32(o[1].x) << 31 | ty | u32(k) << 16 | u32(64 - o[2].imm) << 10 | rdn(d, o[1])), true;
        }
        if (const Enc* e = lookup(to_int, name); e && o.size() >= 2 && d.kind == K::Gpr && !d.sp && sd(o[1])) {
            u32 w = u32(d.x) << 31 | ftype(o[1].size) | rdn(d, o[1]);
            if (o.size() == 2) return ins(e->bits | w), true;
            if (o.size() == 3 && name.starts_with("fcvtz") && o[2].kind == K::Imm && o[2].imm >= 1 && o[2].imm <= (d.x ? 64 : 32))
                return ins((e->bits & ~0x00200000u) | u32(64 - o[2].imm) << 10 | w), true;
        }
        return false;
    }
    bool permutes() {
        if (name == "tbl" || name == "tbx") {
            if (!is({K::Vec, K::List, K::Vec}) || !same(o[0], o[2]) || o[0].size || o[1].size || !o[1].q) return bad(), true;
            return ins(0x0E000000u | vq(o[0]) | o[2].reg << 16 | (o[1].count - 1) << 13 | u32(name == "tbx") << 12 | rdn(o[0], o[1])), true;
        }
        if (name == "ext") {
            if (!is({K::Vec, K::Vec, K::Vec, K::Imm}) || !same(o[0], o[1]) || !same(o[0], o[2]) || o[0].size || o[3].imm < 0
                || o[3].imm >= (o[0].q ? 16 : 8)) return bad(), true;
            return ins(0x2E000000u | vq(o[0]) | o[2].reg << 16 | u32(o[3].imm) << 11 | rdn(o[0], o[1])), true;
        }
        if (name == "dup") {
            if (is({K::Vec, K::Elem}) && o[0].size == o[1].size && (o[0].size < 3 || o[0].q))
                return ins(0x0E000400u | vq(o[0]) | lane5(o[1]) | rdn(o[0], o[1])), true;
            if (is({K::Scalar, K::Elem}) && o[0].size == o[1].size) return ins(0x5E000400u | lane5(o[1]) | rdn(o[0], o[1])), true;
            if (is({K::Vec, K::Gpr}) && o[1].x == (o[0].size == 3) && (o[0].size < 3 || o[0].q) && !o[1].sp)
                return ins(0x0E000C00u | vq(o[0]) | 1u << (16 + o[0].size) | rdn(o[0], o[1])), true;
            return bad(), true;
        }
        if (int k = find(name, {"umov", "smov"}); k >= 0) {
            if (!is({K::Gpr, K::Elem}) || o[0].sp || (k ? o[1].size > (o[0].x ? 2u : 1u) : (o[1].size == 3) != o[0].x)) return bad(), true;
            return ins((k ? 0x0E002C00u : 0x0E003C00u) | u32(o[0].x) << 30 | lane5(o[1]) | rdn(o[0], o[1])), true;
        }
        if (int k = find(name, {"eor3", "bcax"}); k >= 0) {
            if (!is({K::Vec, K::Vec, K::Vec, K::Vec}) || any_of(o, [](const Op& p) { return p.size || !p.q; })) return bad(), true;
            return ins(0xCE000000u | u32(k) << 21 | o[2].reg << 16 | o[3].reg << 10 | rdn(o[0], o[1])), true;
        }
        return false;
    }
    // [xn] and nothing else
    static bool plain(const Op& m) { return m.kind == K::Mem && !m.has_index && !m.pre && !m.imm && m.sym.empty(); }
    static bool gprs(const Op& a) { return a.kind == K::Gpr && !a.sp; }
    // The width that a name's `b` or `h` at the end gives, or that of the register; false for an x register with b or h.
    static bool access(StringView& n, const Op& r, u32& size) {
        size = 2 + u32(r.x);
        if (n.ends_with('b') || n.ends_with('h')) size = n.ends_with('h'), n.remove_suffix(1);
        return size >= 2 || !r.x;
    }
    bool exclusives() {
        static constexpr Enc one[] = {{"ldxr", 0x085F7C00}, {"ldaxr", 0x085FFC00}, {"ldlar", 0x08DF7C00}, {"ldar", 0x08DFFC00},
            {"stllr", 0x089F7C00}, {"stlr", 0x089FFC00}, {"ldapr", 0x38BFC000}};
        static constexpr Enc status[] = {{"stxr", 0x08007C00}, {"stlxr", 0x0800FC00}};
        static constexpr Enc unscaled[] = {{"stlur", 0x19000000}, {"ldapur", 0x19400000}, {"sttr", 0x38000800}, {"ldtr", 0x38400800}};
        static constexpr Enc extending[] = {{"ldapurs", 0x19800000}, {"ldtrs", 0x38800800}};
        if (o.size() < 2 || o.size() > 4) return false;
        StringView n = name;
        const Op& m = o.back();
        u32 size = 0;
        if (int k = find(name, {"ldxp", "ldaxp", "stxp", "stlxp"}); k >= 0) {
            usize a = k >= 2;
            if (o.size() != 3 + a || !gprs(o[0]) || !gprs(o[a]) || !gprs(o[a + 1]) || o[a].x != o[a + 1].x || (a && o[0].x) || !plain(m))
                return bad(), true;
            return ins((a ? 0x88200000u | o[0].reg << 16 : 0x887F0000u) | u32(k & 1) << 15 | u32(o[a].x) << 30 | o[a + 1].reg << 10
                       | m.reg << 5 | o[a].reg), true;
        }
        if (int k = find(name, {"ldraa", "ldrab"}); k >= 0) {
            if (!is({K::Gpr, K::Mem}) || !gprs(o[0]) || !o[0].x || m.has_index || !m.sym.empty() || m.imm & 7 || m.imm < -4096 || m.imm > 4095)
                return bad(), true;
            u32 i = u32(m.imm >> 3);
            return ins(0xF8200400u | u32(k) << 23 | (i >> 9 & 1) << 22 | (i & 0x1FF) << 12 | u32(m.pre) << 11 | m.reg << 5 | o[0].reg), true;
        }
        if (!gprs(o[0])) return false;
        if (o.size() == 3) {
            if (!gprs(o[1]) || !access(n, o[1], size)) return false;
            const Enc* e = lookup(status, n);
            if (!e) return false;
            if (o[0].x || !plain(m)) return bad(), true;
            return ins(e->bits | size << 30 | o[0].reg << 16 | m.reg << 5 | o[1].reg), true;
        }
        if (o.size() != 2 || m.kind != K::Mem) return false;
        for (const Enc& e : extending)
            if (n.starts_with(e.name) && n.size() == e.name.size() + 1) {
                int k = find(n.substr(e.name.size()), {"b", "h", "w"});
                if (k < 0 || (k == 2 && !o[0].x) || m.has_index || m.pre || !m.sym.empty() || m.imm < -256 || m.imm > 255) return bad(), true;
                return ins(e.bits | u32(k) << 30 | u32(!o[0].x) << 22 | (u32(m.imm) & 0x1FF) << 12 | m.reg << 5 | o[0].reg), true;
            }
        if (!access(n, o[0], size)) return false;
        if (const Enc* e = lookup(one, n)) return plain(m) ? ins(e->bits | size << 30 | m.reg << 5 | o[0].reg) : bad(), true;
        if (const Enc* e = lookup(unscaled, n)) {
            if (m.has_index || m.pre || !m.sym.empty() || m.imm < -256 || m.imm > 255) return bad(), true;
            return ins(e->bits | size << 30 | (u32(m.imm) & 0x1FF) << 12 | m.reg << 5 | o[0].reg), true;
        }
        return false;
    }
    // ldadd, swp, cas and their like: the name, then `a` and `l` for acquire and release, then `b` or `h`.
    bool atomics() {
        static constexpr Enc ops[] = {{"add", 0}, {"clr", 1}, {"eor", 2}, {"set", 3}, {"smax", 4}, {"smin", 5}, {"umax", 6}, {"umin", 7}};
        if (o.size() < 2 || !gprs(o[0])) return false;
        auto order = [](StringView s, bool& a, bool& l) {
            a = s.starts_with('a'), s.remove_prefix(a);
            l = s.starts_with('l'), s.remove_prefix(l);
            return s.empty();
        };
        bool a = false, l = false;
        u32 size = 0;
        const Op& m = o.back();
        if (name.starts_with("casp")) {
            if (!order(name.substr(4), a, l)) return false;
            if (o.size() != 5 || !plain(m) || any_of(o, [&](const Op& p) { return &p != &m && (!gprs(p) || p.x != o[0].x); }) || o[0].reg & 1
                || o[2].reg & 1 || o[1].reg != o[0].reg + 1 || o[3].reg != o[2].reg + 1) return bad(), true;
            return ins(0x08207C00u | u32(o[0].x) << 30 | u32(a) << 22 | o[0].reg << 16 | u32(l) << 15 | m.reg << 5 | o[2].reg), true;
        }
        StringView n = name;
        if (!access(n, o[0], size)) return false;
        bool swp = n.starts_with("swp"), cas = n.starts_with("cas"), st = n.starts_with("st") && o.size() == 2;
        if (swp || cas) {
            if (!order(n.substr(3), a, l)) return false;
            if (!is({K::Gpr, K::Gpr, K::Mem}) || !gprs(o[1]) || o[0].x != o[1].x || !plain(m)) return bad(), true;
            if (cas) return ins(0x08A07C00u | size << 30 | u32(a) << 22 | o[0].reg << 16 | u32(l) << 15 | m.reg << 5 | o[1].reg), true;
            return ins(0x38208000u | size << 30 | u32(a) << 23 | u32(l) << 22 | o[0].reg << 16 | m.reg << 5 | o[1].reg), true;
        }
        if (!st && !n.starts_with("ld")) return false;
        for (const Enc& e : ops) {
            if (!n.substr(2).starts_with(e.name) || !order(n.substr(2 + e.name.size()), a, l)) continue;
            if (st ? a : !is({K::Gpr, K::Gpr, K::Mem}) || !gprs(o[1]) || o[0].x != o[1].x) return bad(), true;
            if (!plain(m)) return bad(), true;
            return ins(0x38200000u | size << 30 | u32(a) << 23 | u32(l) << 22 | o[0].reg << 16 | e.bits << 12 | m.reg << 5
                       | (st ? 31 : o[1].reg)), true;
        }
        return false;
    }
    bool pointer_auth() {
        static constexpr StringView keys[] = {"ia", "ib", "da", "db"};
        if (name == "pacga") {
            if (!is({K::Gpr, K::Gpr, K::Gpr}) || !gprs(o[0]) || !gprs(o[1]) || !o[0].x || !o[1].x || !o[2].x) return bad(), true;
            return ins(0x9AC03000u | o[2].reg << 16 | rdn(o[0], o[1])), true;
        }
        if (int k = find(name, {"xpaci", "xpacd"}); k >= 0) return is({K::Gpr}) && o[0].x && !o[0].sp ? ins(0xDAC143E0u | u32(k) << 10 | o[0].reg) : bad(), true;
        bool aut = name.starts_with("aut");
        for (u32 k = 0; k < 4 && (aut || name.starts_with("pac")); ++k) {
            StringView n = name.substr(3);
            bool z = n.size() == 3 && n[1] == 'z'; // paciza
            if (z ? n[0] != keys[k][0] || n[2] != keys[k][1] : n != keys[k]) continue;
            if (!(z ? is({K::Gpr}) : is({K::Gpr, K::Gpr}) && o[1].x) || !o[0].x || o[0].sp || (!z && o[1].reg == 31 && !o[1].sp)) return bad(), true;
            return ins(0xDAC10000u | u32(z) << 13 | (u32(aut) << 2 | k) << 10 | (z ? 31 : o[1].reg) << 5 | o[0].reg), true;
        }
        if (int k = find(name, {"braa", "brab", "blraa", "blrab"}); k >= 0) {
            if (!is({K::Gpr, K::Gpr}) || !o[0].x || !o[1].x || o[0].sp || (o[1].reg == 31 && !o[1].sp)) return bad(), true;
            if (ext) return authenticated(k, o[0].reg, o[1].reg), true;
            return ins(0xD71F0800u | u32(k >> 1) << 21 | u32(k & 1) << 10 | o[0].reg << 5 | o[1].reg), true;
        }
        if (int k = find(name, {"braaz", "brabz", "blraaz", "blrabz"}); k >= 0 && ext && is({K::Gpr}) && o[0].x && !o[0].sp)
            return authenticated(k, o[0].reg, 32), true;
        if (int k = find(name, {"braaz", "brabz", "blraaz", "blrabz"}); k >= 0)
            return is({K::Gpr}) && o[0].x && !o[0].sp ? ins(0xD61F081Fu | u32(k >> 1) << 21 | u32(k & 1) << 10 | o[0].reg << 5) : bad(), true;
        return false;
    }
    // braa and blraa may get a signed id too: check the signature in x16 (or x17), then go through the stub.
    void authenticated(int k, u32 reg, u32 modifier) { // 32: zero
        u32 t = modifier == 16 ? 17 : 16;
        if (reg != t) ins(0xAA0003E0u | reg << 16 | t);
        ins((modifier == 32 ? 0xDAC133E0u : 0xDAC11000u | modifier << 5) | u32(k & 1) << 10 | t);
        by_id(k >> 1, t);
    }
    template <usize N>
    static const A64SysName* sys_name(const A64SysName (&t)[N], const String& n) {
        for (const A64SysName& e : t) if (e.name == n) return &e;
        return nullptr;
    }
    // A system register by name or as s3_0_c1_c2_3: op0:op1:CRn:CRm:op2.
    static bool sys_reg(StringView text, u32& bits) {
        String n = lower(text);
        if (const A64SysName* e = sys_name(a64_sys_regs, n)) return bits = e->bits, true;
        Vec<StringView> f = asm_split(n, '_');
        static constexpr u32 max[] = {3, 7, 15, 15, 7}, width[] = {2, 3, 4, 4, 3};
        if (f.size() != 5) return false;
        bits = 0;
        for (usize k = 0; k < 5; ++k) {
            u32 v = 0;
            char letter = k == 0 ? 's' : k == 2 || k == 3 ? 'c' : 0;
            if (letter && !f[k].starts_with(letter)) return false;
            if (!digits(f[k].substr(letter != 0), v, max[k])) return false;
            bits = bits << width[k] | v;
        }
        return true;
    }
    static bool cr(StringView text, u32& v) { return text.size() > 1 && (text[0] == 'c' || text[0] == 'C') && digits(text.substr(1), v, 15); }
    bool system() {
        static constexpr Enc fixed[] = {{"eret", 0xD69F03E0}, {"eretaa", 0xD69F0BFF}, {"eretab", 0xD69F0FFF}, {"retaa", 0xD65F0BFF},
            {"retab", 0xD65F0FFF}, {"drps", 0xD6BF03E0}, {"cfinv", 0xD500401F}, {"xaflag", 0xD500403F}, {"axflag", 0xD500405F},
            {"ssbb", 0xD503309F}, {"pssbb", 0xD503349F}, {"sb", 0xD50330FF}};
        static constexpr Enc traps[] = {{"svc", 0xD4000001}, {"hvc", 0xD4000002}, {"smc", 0xD4000003}, {"brk", 0xD4200000},
            {"hlt", 0xD4400000}, {"udf", 0}, {"dcps1", 0xD4A00001}, {"dcps2", 0xD4A00002}, {"dcps3", 0xD4A00003}};
        static constexpr StringView scopes[] = {"", "oshld", "oshst", "osh", "", "nshld", "nshst", "nsh", "", "ishld", "ishst", "ish", "",
                                                "ld", "st", "sy"};
        if (const Enc* e = lookup(fixed, name); e && o.empty()) return ins(e->bits), true;
        if (const Enc* e = lookup(traps, name)) {
            bool none = o.empty() && name.starts_with("dcps");
            if (!none && (!is({K::Imm}) || u64(o[0].imm) > 0xFFFF)) return bad(), true;
            return ins(e->bits | (none ? 0 : u32(o[0].imm)) << (name == "udf" ? 0 : 5)), true;
        }
        if (int k = find(name, {"clrex", "", "dsb", "dmb", "isb"}); k >= 0 && k != 1) {
            if (o.size() > 1 || (o.empty() && (k == 2 || k == 3))) return bad(), true;
            String scope = o.empty() ? String("sy") : lower(o[0].text);
            u32 v = 15;
            if (!o.empty() && o[0].kind == K::Imm) {
                if (u64(o[0].imm) > 15) return bad(), true;
                v = u32(o[0].imm);
            } else {
                if (k == 2 && scope.ends_with("nxs")) // dsb ishnxs
                    if (int d = find(scope, {"oshnxs", "nshnxs", "ishnxs", "synxs"}); d >= 0) return ins(0xD503323Fu | u32(d) << 10), true;
                v = 16;
                for (u32 j = 0; j < 16; ++j) if (scope == scopes[j] && (k == 2 || k == 3 || j == 15)) v = j;
                if (v == 16) return bad(), true;
            }
            return ins(0xD503301Fu | v << 8 | u32(k + 2) << 5), true;
        }
        if (int k = find(name, {"wfet", "wfit"}); k >= 0) return is({K::Gpr}) && o[0].x && !o[0].sp ? ins(0xD5031000u | u32(k) << 5 | o[0].reg) : bad(), true;
        if (int k = find(name, {"psb", "tsb"}); k >= 0) return o.size() == 1 && lower(o[0].text) == "csync" ? ins(k ? 0xD503225Fu : 0xD503223Fu) : bad(), true;
        if (name == "rmif") {
            if (!is({K::Gpr, K::Imm, K::Imm}) || !o[0].x || o[0].sp || u64(o[1].imm) > 63 || u64(o[2].imm) > 15) return bad(), true;
            return ins(0xBA000400u | u32(o[1].imm) << 15 | o[0].reg << 5 | u32(o[2].imm)), true;
        }
        if (int k = find(name, {"setf8", "setf16"}); k >= 0) return is({K::Gpr}) && !o[0].x && !o[0].sp ? ins(0x3A00080Du | u32(k) << 14 | o[0].reg << 5) : bad(), true;
        u32 r = 0;
        if (name == "mrs") {
            if (o.size() != 2 || !gprs(o[0]) || !o[0].x || !sys_reg(o[1].text, r)) return bad(), true;
            return ins(0xD5200000u | r << 5 | o[0].reg), true;
        }
        if (name == "msr") {
            static constexpr Enc fields[] = {{"uao", 0xD500407F}, {"pan", 0xD500409F}, {"spsel", 0xD50040BF}, {"ssbs", 0xD503403F},
                {"dit", 0xD503405F}, {"tco", 0xD503409F}, {"daifset", 0xD50340DF}, {"daifclr", 0xD50340FF}};
            if (o.size() != 2) return bad(), true;
            String n = lower(o[0].text);
            if (const Enc* e = lookup(fields, n); e && o[1].kind == K::Imm)
                return u64(o[1].imm) <= 15 ? ins(e->bits | u32(o[1].imm) << 8) : bad(), true;
            if (int k = find(n, {"svcrsm", "svcrza", "svcrsmza"}); k >= 0 && o[1].kind == K::Imm)
                return u64(o[1].imm) <= 1 ? ins(0xD503407Fu | u32(k + 1) << 9 | u32(o[1].imm) << 8) : bad(), true;
            if (n == "pm" && o[1].kind == K::Imm && u64(o[1].imm) <= 1) return ins(0xD501421Fu | u32(o[1].imm) << 8), true;
            if (!gprs(o[1]) || !o[1].x || !sys_reg(o[0].text, r)) return bad(), true;
            return ins(0xD5000000u | r << 5 | o[1].reg), true;
        }
        if (int k = find(name, {"sys", "sysl"}); k >= 0) {
            usize at = usize(k);
            u32 n = 0, m = 0;
            if (o.size() < 4 + at || o.size() > 5 || (k && (!gprs(o[0]) || !o[0].x)) || o[at].kind != K::Imm || u64(o[at].imm) > 7
                || !cr(o[at + 1].text, n) || !cr(o[at + 2].text, m) || o[at + 3].kind != K::Imm || u64(o[at + 3].imm) > 7
                || (!k && o.size() == 5 && (!gprs(o[4]) || !o[4].x))) return bad(), true;
            u32 t = k ? o[0].reg : o.size() == 5 ? o[4].reg : 31;
            return ins((k ? 0xD5280000u : 0xD5080000u) | u32(o[at].imm) << 16 | n << 12 | m << 8 | u32(o[at + 3].imm) << 5 | t), true;
        }
        if (int k = find(name, {"cfp", "dvp", "", "cpp"}); k >= 0 && k != 2)
            return o.size() == 2 && lower(o[0].text) == "rctx" && gprs(o[1]) && o[1].x ? ins(0xD50B7380u | u32(k) << 5 | o[1].reg) : bad(), true;
        if (find(name, {"at", "dc", "ic", "tlbi"}) >= 0) {
            const A64SysName* e = o.empty() ? nullptr : sys_name(a64_sys_ops, String(name) + " " + lower(o[0].text));
            bool reg = o.size() == 2 && gprs(o[1]) && o[1].x;
            if (!e || o.size() > 2 || (o.size() == 2 && !reg) || (e->bits >> 15 && reg && o[1].reg != 31) || (!(e->bits >> 15) && !reg)) return bad(), true;
            return ins(0xD5080000u | (e->bits & 0x7FFFu) << 5 | (reg ? o[1].reg : 31)), true;
        }
        return false;
    }
    bool crypto() {
        static constexpr Enc words[] = {{"sha1su0", 0x5E003000}, {"sha256su1", 0x5E006000}};                   // .4s x 3
        static constexpr Enc hash[] = {{"sha256h", 0x5E004000}, {"sha256h2", 0x5E005000}, {"sha512h", 0xCE608000}, {"sha512h2", 0xCE608400}};
        static constexpr Enc two[] = {{"sha1su1", 0x5E281800, 2}, {"sha256su0", 0x5E282800, 2}, {"sha512su0", 0xCEC08000, 3}};
        static constexpr Enc doubles[] = {{"sha512su1", 0xCE608800}, {"rax1", 0xCE608C00}};                    // .2d x 3
        auto vec = [](const Op& p, u32 size) { return p.kind == K::Vec && p.size == size && p.q; };
        auto sca = [](const Op& p, u32 size) { return p.kind == K::Scalar && p.size == size; };
        if (name == "sha1h") return is({K::Scalar, K::Scalar}) && o[0].size == 2 && o[1].size == 2 ? ins(0x5E280800u | rdn(o[0], o[1])) : bad(), true;
        if (const Enc* e = lookup(two, name)) return o.size() == 2 && vec(o[0], e->max) && vec(o[1], e->max) ? ins(e->bits | rdn(o[0], o[1])) : bad(), true;
        if (name == "xar") {
            if (!is({K::Vec, K::Vec, K::Vec, K::Imm}) || !vec(o[0], 3) || !vec(o[1], 3) || !vec(o[2], 3) || u64(o[3].imm) > 63) return bad(), true;
            return ins(0xCE800000u | o[2].reg << 16 | u32(o[3].imm) << 10 | rdn(o[0], o[1])), true;
        }
        if (o.size() != 3) return false;
        u32 w = o[2].reg << 16 | rdn(o[0], o[1]);
        if (int k = find(name, {"sha1c", "sha1p", "sha1m"}); k >= 0)
            return sca(o[0], 4) && sca(o[1], 2) && vec(o[2], 2) ? ins(0x5E000000u | u32(k) << 12 | w) : bad(), true;
        if (const Enc* e = lookup(hash, name)) return sca(o[0], 4) && sca(o[1], 4) && vec(o[2], name[3] == '5' ? 3 : 2) ? ins(e->bits | w) : bad(), true;
        if (const Enc* e = lookup(words, name)) return vec(o[0], 2) && vec(o[1], 2) && vec(o[2], 2) ? ins(e->bits | w) : bad(), true;
        if (const Enc* e = lookup(doubles, name)) return vec(o[0], 3) && vec(o[1], 3) && vec(o[2], 3) ? ins(e->bits | w) : bad(), true;
        return false;
    }
    // Complex numbers, matrices, bfloat16, the widening half-precision multiplies, rounding to 32 and 64 bits.
    bool newer_vectors() {
        if (int k = find(name, {"fcmla", "fcadd"}); k >= 0) {
            if (o.size() != 4 || o[0].kind != K::Vec || o[1].kind != K::Vec || !same(o[0], o[1]) || !fp_vec(o[0]) || o[3].kind != K::Imm
                || o[3].imm % 90 || o[3].imm < 0 || o[3].imm > 270) return bad(), true;
            u32 rot = u32(o[3].imm / 90), w = vq(o[0]) | o[0].size << 22 | o[2].reg << 16 | rdn(o[0], o[1]);
            if (k) return o[2].kind == K::Vec && same(o[0], o[2]) && rot & 1 ? ins(0x2E00E400u | w | (rot >> 1) << 12) : bad(), true;
            if (o[2].kind == K::Vec && same(o[0], o[2])) return ins(0x2E00C400u | w | rot << 11), true;
            u32 i = u32(o[2].imm);
            if (o[2].kind != K::Elem || o[2].size != o[0].size || o[0].size > 2 || (o[0].size == 2 && !o[0].q) || i >= (o[0].q ? 8u : 4u) >> o[0].size)
                return bad(), true;
            return ins(0x2F001000u | w | rot << 13 | (o[0].size == 1 ? (i & 1) << 21 | (i >> 1) << 11 : i << 11)), true;
        }
        if (int k = find(name, {"sqrdmlah", "sqrdmlsh"}); k >= 0) {
            if (o.size() != 3 || o[0].kind != o[1].kind || !same(o[0], o[1]) || (o[0].size != 1 && o[0].size != 2)
                || (o[0].kind != K::Vec && o[0].kind != K::Scalar)) return bad(), true;
            u32 w = (o[0].kind == K::Vec ? vq(o[0]) : scalar_bits) | o[0].size << 22 | rdn(o[0], o[1]), at = 0;
            if (o[2].kind == o[0].kind && same(o[0], o[2])) return ins(0x2E008400u | u32(k) << 11 | o[2].reg << 16 | w), true;
            if (o[2].kind == K::Elem && o[2].size == o[0].size && by_lane(o[2], at)) return ins(0x2F00D000u | u32(k) << 13 | at | w), true;
            return bad(), true;
        }
        if (int k = find(name, {"sqdmlal", "sqdmlsl", "sqdmull"}); k >= 0 && o.size() == 3 && o[0].kind == K::Scalar) {
            static constexpr u32 bits[] = {0x5E209000, 0x5E20B000, 0x5E20D000}, lane[] = {0x5F003000, 0x5F007000, 0x5F00B000};
            u32 at = 0, size = o[1].size, w = size << 22 | rdn(o[0], o[1]);
            if (o[1].kind != K::Scalar || (size != 1 && size != 2) || o[0].size != size + 1 || o[2].size != size) return bad(), true;
            if (o[2].kind == K::Scalar) return ins(bits[k] | o[2].reg << 16 | w), true;
            return o[2].kind == K::Elem && by_lane(o[2], at) ? ins(lane[k] | at | w) : bad(), true;
        }
        if (int k = find(name, {"fmlal", "fmlsl", "fmlal2", "fmlsl2"}); k >= 0) {
            static constexpr u32 bits[] = {0x0E20EC00, 0x0EA0EC00, 0x2E20CC00, 0x2EA0CC00}, lane[] = {0x0F800000, 0x0F804000, 0x2F808000, 0x2F80C000};
            u32 at = 0;
            if (o.size() != 3 || o[0].kind != K::Vec || o[1].kind != K::Vec || o[0].size != 2 || (o[0].q ? o[1].size != 1 || o[1].q : o[1].size != size_2h))
                return bad(), true;
            u32 w = vq(o[0]) | rdn(o[0], o[1]);
            if (o[2].kind == K::Vec && same(o[1], o[2])) return ins(bits[k] | o[2].reg << 16 | w), true;
            return o[2].kind == K::Elem && o[2].size == 1 && by_lane(o[2], at) ? ins(lane[k] | at | w) : bad(), true;
        }
        if (int k = find(name, {"smmla", "ummla", "usmmla", "bfmmla"}); k >= 0) {
            static constexpr u32 bits[] = {0x4E80A400, 0x6E80A400, 0x4E80AC00, 0x6E40EC00};
            if (!is({K::Vec, K::Vec, K::Vec}) || o[0].size != 2 || !o[0].q || o[1].size != u32(k == 3) || !o[1].q || !same(o[1], o[2])) return bad(), true;
            return ins(bits[k] | o[2].reg << 16 | rdn(o[0], o[1])), true;
        }
        if (int k = find(name, {"bfdot", "bfmlalb", "bfmlalt"}); k >= 0) {
            u32 at = 0;
            if (o.size() != 3 || o[0].kind != K::Vec || o[1].kind != K::Vec || o[0].size != 2 || o[1].size != 1 || (k ? !o[0].q || !o[1].q : o[0].q != o[1].q))
                return bad(), true;
            u32 w = rdn(o[0], o[1]) | (k ? u32(k == 2) << 30 : vq(o[0]));
            if (o[2].kind == K::Vec && same(o[1], o[2])) return ins((k ? 0x2EC0FC00u : 0x2E40FC00u) | o[2].reg << 16 | w), true;
            if (o[2].kind != K::Elem || o[2].size != (k ? 1u : 2u) || !by_lane(o[2], at)) return bad(), true;
            return ins((k ? 0x0FC0F000u : 0x0F40F000u) | at | w), true;
        }
        if (name == "bfcvt") return is({K::Scalar, K::Scalar}) && o[0].size == 1 && o[1].size == 2 ? ins(0x1E634000u | rdn(o[0], o[1])) : bad(), true;
        if (int k = find(name, {"bfcvtn", "bfcvtn2"}); k >= 0)
            return is({K::Vec, K::Vec}) && o[0].size == 1 && o[0].q == bool(k) && o[1].size == 2 && o[1].q ? ins(0x0EA16800u | vq(o[0]) | rdn(o[0], o[1])) : bad(), true;
        if (int k = find(name, {"fcvtxn", "fcvtxn2"}); k >= 0 && is({K::Vec, K::Vec}))
            return o[0].size == 2 && o[0].q == bool(k) && o[1].size == 3 && o[1].q ? ins(0x2E616800u | vq(o[0]) | rdn(o[0], o[1])) : bad(), true;
        if (int k = find(name, {"urecpe", "ursqrte"}); k >= 0)
            return is({K::Vec, K::Vec}) && same(o[0], o[1]) && o[0].size == 2 ? ins(0x0EA1C800u | u32(k) << 29 | vq(o[0]) | rdn(o[0], o[1])) : bad(), true;
        if (name == "fjcvtzs") return is({K::Gpr, K::Scalar}) && gprs(o[0]) && !o[0].x && o[1].size == 3 ? ins(0x1E7E0000u | rdn(o[0], o[1])) : bad(), true;
        if (int k = find(name, {"frint32z", "frint32x", "frint64z", "frint64x"}); k >= 0) {
            if (o.size() != 2 || o[0].kind != o[1].kind || !same(o[0], o[1]) || (o[0].size != 2 && o[0].size != 3)) return bad(), true;
            u32 w = (o[0].size - 2) << 22 | rdn(o[0], o[1]);
            if (o[0].kind == K::Scalar) return ins(0x1E284000u | u32(k) << 15 | w), true;
            return o[0].kind == K::Vec && fp_vec(o[0]) ? ins(0x0E21E800u | u32(k & 1) << 29 | u32(k >> 1) << 12 | vq(o[0]) | w) : bad(), true;
        }
        return false;
    }
    bool prefetches() {
        if (name == "rprfm") {
            int k = o.empty() ? -1 : find(o[0].text, {"pldkeep", "pstkeep", "", "", "pldstrm", "pststrm"});
            if (!o.empty() && o[0].kind == K::Imm && u64(o[0].imm) < 64) k = int(o[0].imm);
            if (o.size() != 3 || k < 0 || o[0].text.empty() || !gprs(o[1]) || !o[1].x || !plain(o[2])) return bad(), true;
            u32 v = u32(k);
            return ins(0xF8A04818u | o[1].reg << 16 | (v >> 5 & 1) << 15 | (v >> 4 & 1) << 13 | (v >> 3 & 1) << 12 | o[2].reg << 5 | (v & 7)), true;
        }
        return false;
    }
    // The operands as the table of SVE and SME instructions has them: small letters, no blanks but `*` between two words, no
    // `#`, and lists written out.
    static String sve_text(StringView s) {
        String r;
        auto word = [](char c) { return std::isalnum(u8(c)) != 0; };
        for (usize i = 0; i < s.size(); ++i) {
            char c = s[i];
            if (c == ' ' || c == '\t') {
                while (i + 1 < s.size() && (s[i + 1] == ' ' || s[i + 1] == '\t')) ++i;
                char n = i + 1 < s.size() ? s[i + 1] : ' ';
                if (!r.empty() && word(r.back()) && (word(n) || n == '#' || (n == '-' && i + 2 < s.size() && std::isdigit(u8(s[i + 2]))))) r += '*';
            } else if (c != '#') r += char(std::tolower(u8(c)));
        }
        for (usize at = 0; (at = r.find('-', at)) != String::npos; ++at) { // z0.s-z3.s
            usize b = r.find_last_of("{,", at), e = r.find_first_of("},", at);
            if (b == String::npos || e == String::npos || (r[b + 1] != 'z' && r[b + 1] != 'p')) continue;
            auto reg = [&](StringView t, u32& v, StringView& kind) {
                usize dot = min(t.find('.'), t.size());
                return kind = t.substr(dot), t[0] == r[b + 1] && digits(t.substr(1, dot - 1), v, 31);
            };
            u32 lo = 0, hi = 0, count = r[b + 1] == 'z' ? 32 : 16;
            StringView k1, k2;
            if (!reg(StringView(r).substr(b + 1, at - b - 1), lo, k1) || !reg(StringView(r).substr(at + 1, e - at - 1), hi, k2) || k1 != k2) continue;
            String list, kind(k1);
            for (u32 v = lo;; v = (v + 1) % count) {
                list += String(1, r[b + 1]) + std::to_string(v) + kind;
                if (v == hi % count) break;
                list += ',';
            }
            r.replace(b + 1, e - b - 1, list);
        }
        return r;
    }
    static bool sve_place(const A64SveField& f, i64 v, const i64* vals, u32& w) {
        if (f.how == '#') return v == i32(f.fixed);
        if (f.how == '=') {
            i64 want = vals[f.fixed & 255] + i8(f.fixed >> 8), mod = f.fixed >> 16;
            return v == (mod ? want & (mod - 1) : want);
        }
        i64 unit = f.how == '3' ? 3 : f.how == 'r' ? 90 : f.how == 'h' ? 256 : 1;
        if (v % unit) return false;
        v = f.how == 'd' ? v - 1 : f.how == 'n' ? -v : v / unit;
        if (v < -0x10000 || v > 0xFFFF) return false;
        u32 held = 0, top = 0;
        for (const char* b = f.bits; *b; b += 2) {
            u32 k = u32(b[0] - 'a');
            held |= 1u << k, top = max(top, k);
            w |= u32(v >> k & 1) << (b[1] - 'A');
        }
        u32 rest = f.fixed;
        if (f.sign && v >> top & 1) rest |= 0x1FFFFu & ~((2u << top) - 1);
        return (u32(v) & 0x1FFFF & ~held) == rest;
    }
    bool sve_row(const A64SveRow& row, StringView t) {
        static constexpr StringView patterns[] = {"pow2", "vl1", "vl2", "vl3", "vl4", "vl5", "vl6", "vl7", "vl8", "vl16", "vl32", "vl64", "vl128", "vl256"};
        static constexpr StringView prefetch[] = {"pldl1keep", "pldl1strm", "pldl2keep", "pldl2strm", "pldl3keep", "pldl3strm", "", "",
                                                  "pstl1keep", "pstl1strm", "pstl2keep", "pstl2strm", "pstl3keep", "pstl3strm"};
        i64 vals[std::size(row.fields)] = {};
        u32 w = row.word, n = 0;
        int size = -1;
        auto take = [&](StringView p) { return t.starts_with(p) && (t.remove_prefix(p.size()), true); };
        for (const char* p = row.text; *p; ++p) {
            if (*p == '@') {
                int k = t.empty() ? -1 : int(StringView("bhsd").find(t[0]));
                if (k < 0 || (size >= 0 && size != k) || !(row.sizes >> k & 1)) return false;
                size = k, t.remove_prefix(1);
                continue;
            }
            if (*p != '%') {
                if (t.empty() || t[0] != *p) return false;
                t.remove_prefix(1);
                continue;
            }
            char c = *++p;
            i64& v = vals[n];
            if (c == 'i' || c == 'I' || c == 'L' || c == 'F' || c == 'P' || c == 'R') {
                usize e = min(t.find_first_of(",]}:"), t.size());
                StringView s = t.substr(0, e);
                t.remove_prefix(e);
                v = -1;
                if (c == 'P') {
                    for (usize k = 0; k < std::size(patterns); ++k) if (s == patterns[k]) v = i64(k);
                    if (s == "mul4" || s == "mul3" || s == "all") v = s == "all" ? 31 : s == "mul3" ? 30 : 29;
                } else if (c == 'R')
                    for (usize k = 0; k < std::size(prefetch); ++k) if (!s.empty() && s == prefetch[k]) v = i64(k);
                if (c == 'F') {
                    String z(s);
                    char* end = nullptr;
                    i32 e8 = fp_imm8(std::strtod(z.c_str(), &end));
                    if (z.empty() || *end || e8 < 0) return false;
                    w |= u32(e8) << 5;
                } else if (v < 0 && !asm_number(s, v)) return false;
                if (c == 'L') {
                    usize dot = StringView(row.text).find('.');
                    int k = size >= 0 ? size : int(StringView("bhsd").find(row.text[dot + 1]));
                    u64 x = u64(v);
                    if (k < 3) {
                        u32 bits = 8u << k;
                        if (v >= i64{1} << bits || v < -(i64{1} << (bits - 1))) return false;
                        for (x &= (u64{1} << bits) - 1; bits < 64; bits *= 2) x |= x << bits;
                    }
                    i32 enc = A64::bitmask_imm(x, 1);
                    if (enc < 0) return false;
                    w |= u32(enc) << 5;
                }
                if (c == 'L' || c == 'F') { ++n; continue; }
                if (c == 'i' && v > 127 && v < 256 && find(name, {"mov", "dup", "cpy"}) >= 0 && (row.sizes ? size == 0 : t.empty() && StringView(row.text).find(".b") != StringView::npos))
                    v -= 256; // the bytes 128 to 255
            } else {
                bool x = c == 'x' || c == 'X' || c == 'y', gp = x || c == 'w' || c == 'W' || c == 'u';
                if (gp && (c == 'X' || c == 'W') && take(c == 'X' ? "sp" : "wsp")) v = 31;
                else if (gp && (c == 'x' || c == 'w') && take(c == 'x' ? "xzr" : "wzr")) v = 31;
                else {
                    if (c != 't' && !take(c == 'c' ? StringView("pn") : gp ? (x ? StringView("x") : StringView("w")) : StringView(&c, 1))) return false;
                    usize e = 0;
                    while (e < t.size() && std::isdigit(u8(t[e]))) ++e;
                    u32 r = 0;
                    if (!digits(t.substr(0, e), r, gp ? 30 : 31)) return false;
                    v = r, t.remove_prefix(e);
                }
            }
            if (!sve_place(a64_sve_fields[row.fields[n]], v, vals, w)) return false;
            ++n;
        }
        return t.empty() && (ins(w | (size > 0 ? u32(size) << 22 : 0)), true);
    }
    bool sve(StringView rest) {
        auto known = [&](StringView n, StringView text) {
            auto row = std::ranges::lower_bound(a64_sve_rows, n, {}, [](const A64SveRow& r) { return StringView(r.name); });
            for (; row != std::end(a64_sve_rows) && row->name == n; ++row)
                if (sve_row(*row, text)) return true;
            return false;
        };
        if (int k = find(name, {"smstart", "smstop"}); k >= 0) {
            int m = rest.empty() ? 2 : find(lower(rest), {"sm", "za"});
            if (m < 0) return bad(), true;
            return ins(0xD503407Fu | u32(m + 1) << 9 | u32(!k) << 8), true;
        }
        if (rest.find_first_of("zZpP") == StringView::npos && !std::ranges::binary_search(a64_sve_rows, name, {}, [](const A64SveRow& r) { return StringView(r.name); }))
            return false;
        String text = sve_text(rest);
        if (known(name, text)) return true;
        if (usize at = text.find("za."), end = text.find(']'), list = text.find('{'); // the size of the group may be left out
            at != String::npos && end != String::npos && list != String::npos && text.find("vgx") == String::npos) {
            auto regs = std::count(text.begin() + isize(list), text.begin() + isize(min(text.find('}', list), text.size())), ',') + 1;
            if (known(name, text.substr(0, end) + ",vgx" + std::to_string(regs) + text.substr(end))) return true;
        }
        if (text.ends_with(",lsl*8")) { // #1, lsl #8 is #256
            String t = text.substr(0, text.size() - 6);
            i64 v = 0;
            usize c = t.rfind(',');
            if (c != String::npos && asm_number(StringView(t).substr(c + 1), v) && v >= -128 && v < 256)
                return known(name, t.substr(0, c + 1) + std::to_string(v * 256));
        }
        for (usize at : {usize{0}, text.find(',') + 1}) // a list of one register may do without its braces
            if (usize e = text.find(',', at); e != String::npos && text[at] == 'z' && (at == 0 || name.starts_with("tb"))
                && known(name, text.substr(0, at) + "{" + text.substr(at, e - at) + "}" + text.substr(e))) return true;
        if (name == "fmov" && (text.ends_with(",0.0") || text.ends_with(",0"))) // no floating-point immediate, but all bits 0
            return known("mov", text.ends_with(".0") ? text.substr(0, text.size() - 2) : text);
        if (name == "zero" && text.starts_with('{') && text.ends_with('}')) { // the 64-bit tiles that make up those named
            u32 mask = 0;
            if (text == "{za}") mask = 255;
            else if (text != "{}")
                for (StringView f : asm_split(StringView(text).substr(1, text.size() - 2), ',')) {
                    int k = f.size() == 5 && f.starts_with("za") && f[3] == '.' ? int(StringView("bhsd").find(f[4])) : -1;
                    if (k < 0 || f[2] < '0' || f[2] >= '0' + (1 << k)) return bad(), true;
                    for (u32 d = u32(f[2] - '0'); d < 8; d += 1u << k) mask |= 1u << d;
                }
            return ins(0xC0080000u | mask), true;
        }
        // comparisons the other way round, and logical operations with the complement of an immediate
        static constexpr StringView turned[][2] = {{"cmple", "cmpge"}, {"cmplo", "cmphi"}, {"cmpls", "cmphs"}, {"cmplt", "cmpgt"},
            {"facle", "facge"}, {"faclt", "facgt"}, {"fcmle", "fcmge"}, {"fcmlt", "fcmgt"}};
        usize last = text.rfind(','), mid = last == String::npos || !last ? String::npos : text.rfind(',', last - 1);
        if (mid == String::npos) return false;
        for (const auto& [from, to] : turned)
            if (name == from) return known(to, text.substr(0, mid + 1) + text.substr(last + 1) + "," + text.substr(mid + 1, last - mid - 1));
        i64 v = 0;
        if (int k = find(name, {"bic", "orn", "eon"}); k >= 0 && asm_number(StringView(text).substr(last + 1), v)) {
            int size = int(StringView("bhsd").find(text[last - 1]));
            u64 all = size < 0 || size == 3 ? ~u64{0} : (u64{1} << (8 << size)) - 1;
            static constexpr StringView plain[] = {"and", "orr", "eor"};
            return known(plain[k], text.substr(0, last + 1) + std::to_string(i64(~u64(v) & all)));
        }
        return false;
    }
    bool vectors() {
        if (o.size() == 3 && o[2].kind == o[0].kind && o[1].kind == o[0].kind && (o[0].kind == K::Vec || o[0].kind == K::Scalar)) {
            static constexpr StringView turned[][2] = {{"fcmlt", "fcmgt"}, {"fcmle", "fcmge"}, {"faclt", "facgt"}, {"facle", "facge"}};
            for (const auto& [from, to] : turned)
                if (name == from) { name = to, std::swap(o[1], o[2]); break; }
        }
        return three_same() || by_element() || three_long() || two_misc() || shift_immediate() || vector_immediate() || floats()
            || permutes() || dot() || newer_vectors() || crypto();
    }

    void directive(StringView d, StringView arg) {
        if (d == ".align" || d == ".p2align" || d == ".balign") {
            i64 v = 0;
            if (!asm_number(asm_trim(arg.substr(0, arg.find(','))), v) || v < 0 || v > (d == ".balign" ? 4096 : 12))
                return fail("bad alignment in '" + String(d) + "'");
            usize a = d == ".balign" ? usize(v) : usize{1} << v;
            if (a & (a - 1)) return fail("alignment not a power of 2");
            while (a && out.size() % min(a, usize{4})) out += '\0';
            if (a < 4) return;
            max_align = max(max_align, a);
            while (out.size() % a) ins(0xD503201Fu);
            return;
        }
        if (d.starts_with(".aeabi_") || d == ".arch" || d == ".arch_extension" || d == ".cpu" || d == ".func" || d == ".endfunc") return;
        if (d == ".ltorg" || d == ".pool") return pool();
        if (d == ".inst") {
            if (out.size() % 4) return fail("an instruction at an unaligned address");
            for (StringView s : asm_split(arg, ',')) {
                i64 v = 0;
                if (!asm_number(asm_trim(s), v) || v < INT32_MIN || v > i64(UINT32_MAX))
                    return fail("'" + String(asm_trim(s)) + "' is not a 32-bit number");
                ins(u32(v));
            }
            return;
        }
        if (int w = asm_data_width(d)) {
            for (StringView s : asm_split(arg, ',')) {
                i64 v = 0;
                if (AsmDifference d; !asm_number(asm_trim(s), v) && asm_difference(s, d)) {
                    differences.push_back({std::move(d), u32(out.size()), stmt_no, w});
                    out.append(usize(w), '\0');
                    continue;
                }
                if (!asm_number(asm_trim(s), v)) return fail("'" + String(asm_trim(s)) + "' is not a number");
                for (int k = 0; k < w; ++k) out += char(v >> (8 * k));
            }
            return;
        }
        fail("the directive '" + String(d) + "' in arm64 code is not supported by FTLC yet");
    }
    // Apple's spelling of vector instructions: `add.4s v0, v1, v2`. The suffix is the type of the first vector; the types of
    // the others follow from the instruction. Gives the usual spelling, or "".
    static String apple_vectors(StringView s) {
        usize sp = min(s.find_first_of(" \t"), s.size()), dot = s.find('.');
        String mn = lower(s.substr(0, min(sp, dot))), type = dot < sp ? lower(s.substr(dot + 1, sp - dot - 1)) : "";
        StringView rest = s.substr(sp);
        static constexpr StringView types[] = {"8b", "16b", "2h", "4h", "8h", "2s", "4s", "1d", "2d", "1q", "b", "h", "s", "d"};
        if (!type.empty() && !contains(types, StringView(type))) return "";
        auto in = [&](InitList<StringView> l) { return contains(l, StringView(mn)); };
        // Written without a type, of 128 bits to clang: udot v0, v1, v2[1]
        if (type.empty() && rest.contains('[') && in({"sdot", "udot", "usdot", "sudot", "fmlal", "fmlsl", "fmlal2", "fmlsl2"})) type = "4s";
        if (type.empty() && mn != "mov") return "";
        const bool high = mn.ends_with('2') && mn != "rev32", lanes_only = type.size() == 1;
        if (high) mn.pop_back();
        const char elem = type.empty() ? 0 : type.back();
        const bool full = type == "16b" || type == "8h" || type == "4s" || type == "2d";
        auto step = [](char e, int by) { usize k = StringView("bhsdq").find(e) + usize(by); return k < 5 ? "bhsdq"[k] : e; };
        auto whole = [](char e, bool wide) { return std::to_string((wide ? 16 : 8) >> StringView("bhsdq").find(e)) + e; };
        String others = type, lane(1, elem); // of the operands after the first, and of `v3[1]`
        bool second_same = false;
        const bool narrow = in({"shrn", "rshrn", "sqshrn", "sqrshrn", "uqshrn", "uqrshrn", "sqshrun", "sqrshrun", "xtn", "sqxtn",
                                "uqxtn", "sqxtun", "addhn", "raddhn", "subhn", "rsubhn", "bfcvtn"});
        const bool wide = in({"saddw", "uaddw", "ssubw", "usubw"});
        const bool longer = wide || in({"sshll", "ushll", "shll", "sxtl", "uxtl", "saddl", "uaddl", "ssubl", "usubl", "sabdl", "uabdl",
                                        "sabal", "uabal", "smull", "umull", "smlal", "umlal", "smlsl", "umlsl", "sqdmull", "sqdmlal",
                                        "sqdmlsl", "pmull"});
        if (lanes_only || type.empty()) {}
        else if (narrow) others = whole(step(elem, 1), true);
        else if (longer) others = whole(step(elem, -1), high), lane[0] = step(elem, -1), second_same = wide;
        else if (in({"saddlp", "uaddlp", "sadalp", "uadalp", "bfdot", "bfmlalb", "bfmlalt", "bfmmla"}))
            others = whole(step(elem, -1), full), lane[0] = step(elem, -1);
        else if (in({"sdot", "udot", "usdot", "sudot", "smmla", "ummla", "usmmla"})) others = full ? "16b" : "8b", lane = "4b";
        else if (in({"fmlal", "fmlsl"})) others = full ? "4h" : "2h", lane = "h";
        const bool bf = in({"bfdot"}), table = in({"tbl", "tbx"});
        if (bf) lane = "2h";
        String out = mn + (high ? "2" : "");
        bool braces = false, changed = false;
        int n = 0; // vectors before this one
        for (usize k = 0; k < rest.size();) {
            char c = rest[k];
            braces = c == '{' || (braces && c != '}');
            usize e = k + 1;
            while (e < rest.size() && std::isalnum(u8(rest[e]))) ++e;
            bool vec = (c == 'v' || c == 'V') && e > k + 1 && e <= k + 3 && std::isdigit(u8(rest[k + 1])) && std::isdigit(u8(rest[e - 1]))
                && (e == rest.size() || rest[e] != '.');
            if (std::isalpha(u8(c)) || std::isdigit(u8(c)) || c == '_') {
                out += rest.substr(k, e - k);
                if (vec) {
                    bool indexed = !braces && e < rest.size() && rest[e] == '[';
                    String t = indexed ? lane : lanes_only ? type : table && braces ? "16b" : n == 0 || (second_same && n == 1) ? type : others;
                    if (type.empty()) { // mov h0, v1[2]
                        usize r0 = rest.find_first_not_of(" \t");
                        t = indexed && r0 != StringView::npos ? String(1, char(std::tolower(u8(rest[r0])))) : "";
                        if (t == "w") t = "s";
                        if (t == "x") t = "d";
                    }
                    if (t.empty()) return "";
                    out += "." + t, changed = true, ++n;
                }
                k = e;
                continue;
            }
            out += c, ++k;
        }
        return changed ? out : "";
    }
    void statement(StringView s) {
        String usual; // the same instruction, where Apple spells it differently
        if (usize v = s.find_first_of("vV"); v != StringView::npos && v > 0) usual = apple_vectors(asm_trim(s));
        if (!usual.empty()) s = usual;
        s = asm_trim(s);
        for (usize c; (c = s.find(':')) != StringView::npos && c > 0
                      && std::ranges::all_of(s.substr(0, c), [](char ch) { return std::isalnum(u8(ch)) || ch == '_' || ch == '.' || ch == '$'; });
             s = asm_trim(s.substr(c + 1)))
            labels.push_back({String(s.substr(0, c)), out.size(), stmt_no});
        if (s.empty()) return;
        usize sp = s.find_first_of(" \t");
        name_text = lower(s.substr(0, sp)), name = name_text;
        StringView rest = sp == StringView::npos ? StringView() : asm_trim(s.substr(sp));
        if (name[0] == '.') return directive(name, rest);
        if (out.size() % 4) return fail("an instruction at an unaligned address");
        if (sve(rest)) return;
        o.clear();
        for (StringView f : split(rest))
            if (!operand(f, o.emplace_back())) return fail("bad operand '" + String(f) + "'");
        if (branches() || system() || pointer_auth() || exclusives() || atomics() || prefetches() || load_store() || vector_memory() || add_sub() || logical() || moves() || vectors()) return;
        fail("the arm64 instruction '" + String(s) + "' is not supported by FTLC yet");
    }
    void resolve() {
        for (const Difference& d : differences) {
            const Label *a = nullptr, *b = nullptr;
            for (const Label& l : labels) {
                if (l.name == d.of.plus) a = &l;
                if (l.name == d.of.minus) b = &l;
            }
            stmt_no = d.stmt;
            if (!a || !b) return fail("the difference '" + d.of.plus + "-" + d.of.minus + "' needs both labels here");
            i64 v = (i64(a->pos) - i64(b->pos) + d.of.add) >> d.of.shift;
            for (int k = 0; k < d.width; ++k) out[d.at + usize(k)] = char(v >> (8 * k));
        }
        for (const Fixup& f : fixups) {
            stmt_no = f.stmt;
            StringView n = f.label;
            const Label* t = nullptr;
            char dir = n.back();
            if (n[0] >= '0' && n[0] <= '9' && (dir == 'b' || dir == 'f')) {
                for (const Label& l : labels)
                    if (l.name == n.substr(0, n.size() - 1)) {
                        if (dir == 'b' && l.stmt <= f.stmt) t = &l;
                        if (dir == 'f' && l.stmt > f.stmt && !t) t = &l;
                    }
            } else {
                for (const Label& l : labels) if (l.name == n) t = &l;
            }
            bool page = f.kind == 'P' || f.kind == 'L';
            if (!t) {
                if (!ext || (f.kind != 'j' && !page)) return fail("undefined label '" + f.label + "'");
                ext->push_back({f.label, f.add, f.at, u32(f.stmt), f.kind});
                continue;
            }
            if (page && ext && exported && exported->contains(f.label)) {
                ext->push_back({f.label, f.add, f.at, u32(f.stmt), f.kind});
                continue;
            }
            if (page) {
                if (!ext) return fail("the page address of code label '" + f.label + "' is not supported here");
                ext->push_back({"", i64(t->pos) + f.add, f.at, u32(f.stmt), f.kind});
                continue;
            }
            i64 rel = i64(t->pos) - i64(f.at) + f.add;
            u32 bits = f.kind == 'j' ? 26 : f.kind == 'c' ? 19 : f.kind == 'a' ? 21 : 14, w = 0;
            if (f.kind != 'a' && rel & 3) return fail("unaligned target '" + f.label + "'");
            if (f.kind != 'a') rel /= 4;
            if (rel < -(i64{1} << (bits - 1)) || rel >= i64{1} << (bits - 1)) return fail("branch out of range of '" + f.label + "'");
            for (u32 k = 0; k < 4; ++k) w |= u32(u8(out[f.at + k])) << (8 * k);
            if (f.kind == 'a') w |= (u32(rel) & 3) << 29 | (u32(rel >> 2) & 0x7FFFF) << 5;
            else w |= (u32(rel) & ((1u << bits) - 1)) << (f.kind == 'j' ? 0 : 5);
            for (u32 k = 0; k < 4; ++k) out[f.at + k] = char(w >> (8 * k));
        }
    }
};

}

String assemble_a64(StringView text, String& out, Vec<AsmSymRef>* ext, Vec<Pair<String, usize>>* labels, usize* align,
                    usize* failed_line, const UnorderedSet<String>* exported) {
    A64Gas a{.out = out, .ext = ext, .exported = exported};
    for (StringView line : asm_split(text, '\n')) {
        a.statement(line);
        if (!a.err.empty()) break;
        ++a.stmt_no;
    }
    if (a.err.empty()) a.pool(), a.resolve();
    if (labels)
        for (const A64Gas::Label& l : a.labels)
            if (l.name[0] < '0' || l.name[0] > '9') labels->push_back({l.name, l.pos});
    if (align) *align = a.max_align;
    if (failed_line) *failed_line = a.stmt_no;
    return a.err;
}

String a64_plain_immediates(StringView text) {
    String out;
    for (usize k = 0, quote = 0, begins = 1; k < text.size(); ++k) {
        char c = text[k];
        if (c == '"' && (!k || text[k - 1] != '\\')) quote ^= 1;
        if (!quote && c == '\'' && k + 1 < text.size()) { // a character, which may be a quote or a slash
            char v;
            usize n = asm_character(text, k, v);
            out += text.substr(k, n);
            k += n - 1, begins = 0;
            continue;
        }
        if (!quote && text.substr(k, 2) == "//") {
            while (k + 1 < text.size() && text[k + 1] != '\n') ++k;
            continue;
        }
        if (!quote && text.substr(k, 2) == "/*") {
            usize e = min(text.find("*/", k + 2), text.size());
            out += ' ';
            for (char x : text.substr(k, e - k))
                if (x == '\n') out += x, begins = 1;
            k = e + 1;
            continue;
        }
        if (target_os_macos && !quote && c == '%' && text.substr(k, 2) == "%%") c = ';', ++k;
        else if (target_os_macos && !quote && c == ';') c = '#', begins = 1;
        if (!quote && c == '#' && begins) {
            while (k < text.size() && text[k] != '\n') ++k;
            if (k < text.size()) out += '\n';
            continue;
        }
        if (c == '\n' || (!quote && c == ';')) begins = 1, quote = c == '\n' ? 0 : quote;
        else if (c != ' ' && c != '\t') begins = 0;
        if (quote || c != '#') out += c;
    }
    return out;
}

bool a64_register(StringView name, int& num, int& fp) {
    fp = 0;
    if (name == "sp" || name == "wsp") return num = 31, true;
    if (name == "fp" || name == "lr") return num = name == "fp" ? 29 : 30, true;
    if (name.size() < 2 || name.size() > 3 || !StringView("xwrvqdshbz").contains(name[0])) return false;
    num = 0, fp = !StringView("xwr").contains(name[0]);
    for (char c : name.substr(1)) {
        if (c < '0' || c > '9') return false;
        num = num * 10 + (c - '0');
    }
    return num < (fp ? 32 : 31) && (name[1] != '0' || name.size() == 2);
}

bool a64_logical_immediate(u64 v, bool is64) { return A64::bitmask_imm(v, is64) >= 0; }

// For each register that a call may use, a stub: an address goes on unchanged, an id (below 65536) goes to its entry in
// the table at the end, where the caller puts a branch to the function. Only x16 and x17 change, as for a linker's stub, and
// nothing for an address in a macOS image (bit 32 is set in those), so that jumps inside a function are safe.
String a64_call_by_id(usize ids) {
    String out;
    auto ins = [&](u32 w) { for (int k = 0; k < 4; ++k) out += char(w >> (8 * k)); };
    for (u32 r = 0; r < 30; ++r) {
        u32 t = r == 16 ? 17 : 16;
        i64 table = i64(30 * a64_by_id_stub_size) - i64(out.size() + 12);
        ins(0x37000000u | 1u << 31 | 0u << 19 | 6 << 5 | r);                        // tbnz xr, #32, 1f
        ins(0xD350FC00u | r << 5 | t);                                              // lsr  t, xr, #16
        ins(0xB5000000u | 4 << 5 | t);                                              // cbnz t, 1f
        ins(0x10000000u | u32(table & 3) << 29 | (u32(table >> 2) & 0x7FFFF) << 5 | t); // adr t, table
        ins(0x8B000800u | r << 16 | t << 5 | t);                                    // add  t, t, xr, lsl #2
        ins(0xD61F0000u | t << 5);                                                  // br   t
        ins(0xD61F0000u | r << 5);                                                  // 1: br xr
    }
    for (usize k = 0; k < ids; ++k) ins(0xD4200000u);                               // brk: no function that asm can call
    return out;
}

}
