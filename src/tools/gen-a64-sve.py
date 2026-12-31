#!/usr/bin/env python3
"""usage: src/tools/gen-a64-sve.py [output.h [cache]]    cache: a file that keeps what LLVM said, for the next run
Writes the table of SVE and SME instructions of Apple's chips that ftlc's arm64 assembler uses (arch/a64/sve_table.h).

Nothing is typed in by hand: words are disassembled by LLVM, texts of the same shape are put together, and for each number
in the text the bits of the word that hold it are worked out. Every row is then checked: new values are encoded from
the table alone and LLVM has to read them back as the same text."""
import multiprocessing, os, pickle, random, re, struct, subprocess, sys, tempfile
CPU = 'apple-m4'; rnd = random.Random(1)
tmp = tempfile.mkdtemp()
PATTERNS = ['pow2'] + ['vl%d' % k for k in range(1, 9)] + ['vl16', 'vl32', 'vl64', 'vl128', 'vl256'] + [None] * 15 + ['mul4', 'mul3', 'all']
PRF = [a + b + c for a in ('pld', 'pst') for b in ('l1', 'l2', 'l3') for c in ('keep', 'strm')]
PRF = PRF[:6] + [None] * 2 + PRF[6:] + [None] * 2

def disassemble(words, *flags):
    s = os.path.join(tmp, 'e%d.s' % os.getpid()); obj = s[:-1] + 'o'; n = max(len(words), 2)
    open(s, 'w').write('.text\n.inst 0x55667788\n.inst 0x11223344\n.rept %d\nnop\n.endr\n' % (n - 2))
    subprocess.run(['clang', '--target=aarch64-linux-gnu', '-c', s, '-o', obj], check=True)
    d = bytearray(open(obj, 'rb').read()); at = d.index(struct.pack('<Q', 0x1122334455667788))
    d[at:at + 4 * len(words)] = struct.pack('<%dI' % len(words), *words); open(obj, 'wb').write(d)
    out = subprocess.run(['objdump', '-d', '--no-print-imm-hex', '--no-show-raw-insn', '--no-leading-addr', '--mcpu=' + CPU, *flags, obj],
                         capture_output=True, text=True).stdout
    r = [l.strip() for l in out.split('\n') if l.startswith((' ', '\t'))][:len(words)]
    assert len(r) == len(words), (len(r), len(words)); return r

def normal(text):
    """The text as ftlc compares it: no blanks but `*` between words, no `#`, lists written out."""
    t = re.sub(r'\s*(//|;).*', '', text).strip().lower()
    name, _, rest = t.replace('\t', ' ').partition(' ')
    rest = re.sub(r'(?<=[a-z0-9])\s+(?=[a-z0-9#]|-\d)', '*', rest.strip())
    rest = re.sub(r'[\s#]', '', rest)
    def spread(m):
        k, a, s, b = m[1], int(m[2]), m[3], int(m[4]); mod = 32 if k == 'z' else 16
        return ','.join('%s%d%s' % (k, (a + j) % mod, s) for j in range((b - a) % mod + 1))
    return name, re.sub(r'\b(z|p)(\d+)(\.[bhsdq])-\1(\d+)\3', spread, rest)

TOKEN = re.compile(r'(?<![a-z0-9.])(?:(?P<reg>pn|[zpxwbhsdqv])(?P<n>\d+)|(?P<zr>[xw])zr|(?P<za>za)(?P<zn>\d+)'
                   r'|(?P<pat>pow2|vl\d+|mul[34]|all)(?![a-z0-9])|(?P<prf>p(?:ld|st)l[123](?:keep|strm)))'
                   r'|(?<![a-z0-9.])(?P<fp>-?\d+\.\d+)|(?<![a-z0-9.])(?P<int>-?(?:0x[0-9a-f]+|\d+))(?![a-z])')
def shape(word, text):
    name, rest = normal(text); vals = []
    logical = word & 0xFF3C0000 == 0x05000000
    def slot(m):
        if m['reg']: vals.append(int(m['n'])); return '%' + ('c' if m['reg'] == 'pn' else m['reg'])
        if m['zr']: vals.append(31); return '%' + m['zr']
        if m['za']: vals.append(int(m['zn'])); return 'za%t'
        if m['pat']: vals.append(PATTERNS.index(m['pat'])); return '%P'
        if m['prf']: vals.append(PRF.index(m['prf'])); return '%R'
        if m['fp']:
            if name not in ('fmov', 'fdup', 'fcpy'): return m['fp']
            vals.append(float(m['fp'])); return '%F'
        v = int(m['int'], 0)
        if logical: vals.append(v); return '%L'
        vals.append(v)
        if v % 256 == 0 and v and re.match(r'(mov|dup|cpy|add|subr?|[su]q(add|sub))$', name) and re.search(r'\.[hsd]', rest) \
           and '[' not in rest and rest.endswith(m[0]): return '%I'
        return '%i'
    pat = TOKEN.sub(slot, rest)
    if m := re.match(r'\{%z\.[bhsdq](,%z\.[bhsdq])+\}', pat): # {z0.s, z8.s}: the bits lie elsewhere than for {z0.s, z1.s}
        if (vals[1] - vals[0]) % 32 != 1: pat += '~'
    return name, pat, tuple(vals)

# what a value goes through before its bits are used: as it is, 1 less, negated, a multiple of 3, of 90, of 256
T = {'v': lambda v: v, 'd': lambda v: v - 1, 'n': lambda v: -v, '3': lambda v: v // 3, 'r': lambda v: v // 90, 'h': lambda v: v >> 8}
UNIT = {'3': 3, 'r': 90, 'h': 256}
WIDTH = 17
class Row:
    def __init__(self): self.samples = {}
rows = {}; seen = set()
def shapes(words):
    out = {}
    for flags in ((), ('-M', 'no-aliases')):
        for w, t in zip(words, disassemble(words, *flags)):
            if '<unknown>' in t or t.startswith('udf'): continue
            name, pat, vals = shape(w, t)
            if name == 'zero' and '%t' in pat: continue # a mask: ftlc has code for it
            out.setdefault((name, pat), {})[w] = vals
    return out
def parts(l, n): return [l[k::n] for k in range(n)]
def learn(pool, words):
    before = len(rows); words = list(words); rnd.shuffle(words) # else the first to come are alike, and fill the rows
    for part in pool.imap(shapes, parts(words, 24)):
        for key, samples in part.items():
            seen.update(w >> 10 for w in samples)
            r = rows.setdefault(key, Row())
            if len(r.samples) < 1500: r.samples.update(samples)
    return len(rows) - before

def fit(r, pat):
    """base word, ties {slot: (slot, difference, modulus)}, fields {slot: (transform, [(value bit, word bit)], min, max, step)}"""
    ws = list(r.samples); vs = [r.samples[w] for w in ws]; n = len(vs[0]); kinds = re.findall(r'%(.)', pat)
    const = {i for i in range(n) if kinds[i] in 'iIP' and len({v[i] for v in vs}) == 1}
    ties = {}
    for j in range(n):
        if j in const: continue
        for i in range(j):
            if kinds[i] != kinds[j] and {kinds[i], kinds[j]} != {'x', 'w'} or i in ties or i in const or kinds[i] in 'LF': continue
            m = {'z': 32, 'p': 16, 'x': 32, 'w': 32}.get(kinds[i], 0)
            d = {(v[j] - v[i]) % m if m else v[j] - v[i] for v in vs}
            if len(d) == 1: ties[j] = (i, d.pop(), m); break
    free = [i for i in range(n) if i not in ties and i not in const]
    varying = 0
    for w in ws: varying |= w ^ ws[0]
    fields = {i: ['v', []] for i in free}; lost = []; unsure = 0
    for i in free: # known layouts
        if kinds[i] == 'L': varying &= ~(0x1FFF << 5)
        if kinds[i] == 'F':
            f8 = 0x1FE0; varying &= ~f8
    bits = [b for b in range(32) if varying >> b & 1]
    cand = {b: [] for b in bits}
    cols = {}
    for i in free:
        if kinds[i] in 'LF': continue
        for t in T:
            if any(v[i] % UNIT.get(t, 1) for v in vs): continue
            tv = [T[t](v[i]) for v in vs]
            for k in range(WIDTH):
                c = 0
                for s, x in enumerate(tv): c |= (x >> k & 1) << s
                cols.setdefault(c, []).append((i, t, k))
    for b in bits:
        c = 0
        for s, w in enumerate(ws): c |= (w >> b & 1) << s
        cand[b] = cols.get(c, [])
        if not cand[b]: lost.append(b)
    if lost: return None, lost
    def valid(t, enc, vs, i): # the bits that the word does not hold: all of them known, or the sign
        tv = [T[t](v[i]) & (1 << WIDTH) - 1 for v in vs]; top = max(enc, default=0); fixed = sign = 0; signed = False
        for k in range(WIDTH):
            if k in enc: continue
            got = {x >> k & 1 for x in tv}
            if len(got) == 1: fixed |= got.pop() << k
            elif k > top and all(x >> k & 1 == x >> top & 1 for x in tv): signed = True
            else: return None
        return fixed, signed
    def order(vs, i): return [t for t in T if not any(v[i] % UNIT.get(t, 1) for v in vs)]
    # one transform per slot: the first that explains all of its bits, and leaves none of the value unexplained
    slot_of = {}
    for b in bits:
        s = {c[0] for c in cand[b]}; unsure += len(s) > 1; slot_of[b] = min(s)
    for i in free:
        mine = [b for b in bits if slot_of[b] == i]
        if kinds[i] in 'LF': continue
        for t in order(vs, i):
            l = [next((k for (s, u, k) in cand[b] if s == i and u == t), None) for b in mine]
            if None not in l and kinds[i] not in 'iI' and any(len({k for (x, u, k) in cand[b] if x == i and u == t}) > 1 for b in mine): unsure += 1
            if None not in l and (known := valid(t, set(l), vs, i)): fields[i] = [t, sorted(zip(l, mine)), known]; break
        else: return None, mine
    out = {}
    for i in free:
        if kinds[i] in 'LF': out[i] = (kinds[i], (), 0, False)
        else: out[i] = (fields[i][0], tuple(fields[i][1]), *fields[i][2])
    base = ws[0]
    for i in free:
        if kinds[i] == 'L': base &= ~(0x1FFF << 5)
        elif kinds[i] == 'F': base &= ~0x1FE0
        else:
            for k, b in out[i][1]: base &= ~(1 << b)
    # what 31 is in an x or w register: xzr (x), the stack pointer (n, below), or nothing (y)
    r31 = {i: 'x' if any(v[i] == 31 for v in vs) else 'y' for i in range(n) if kinds[i] in 'xw'}
    return (base, ties, out, const, vs[0], unsure, r31), []

def words_near(r, some):
    ws = list(r.samples); w0 = rnd.choice(ws); out = [w0 ^ 1 << b for b in range(32)]; loose = 0
    for w in ws: loose |= w ^ w0
    for _ in range(some // 2): # one register in several places, for the aliases that ask for that
        w = w0 & ~loose | rnd.getrandbits(32) & loose; v = rnd.getrandbits(5)
        for at in rnd.sample((0, 5, 10, 16), rnd.choice((2, 3))):
            m = (31 if loose >> at + 4 & 1 and at != 10 else 15) << at; w = w & ~m | v << at & m
        out.append(w)
    if loose:
        out += [w0 & ~loose, w0 | loose] + [w0 & ~loose | rnd.getrandbits(32) & loose for _ in range(some)]
        out += [w0 & ~loose | 1 << b for b in range(32) if loose >> b & 1] + [(w0 | loose) & ~(1 << b) for b in range(32) if loose >> b & 1]
    return out

def some_value(field, r, turn):
    t, bits, fixed, signed = field; x = fixed
    for k, b in bits: x |= (0 if turn == 0 else 1 if turn == 1 else r.getrandbits(1)) << k
    if signed and x >> max(k for k, _ in bits) & 1: x -= 1 << max(k for k, _ in bits) + 1
    elif fixed >> WIDTH - 1: x -= 1 << WIDTH
    return {'v': x, 'd': x + 1, 'n': -x, '3': 3 * x, 'r': 90 * x, 'h': x << 8}[t]
def encode(f, vals):
    base, ties, fields, const = f[:4]; w = base
    for i, (t, bits, *_r) in fields.items():
        for k, b in bits: w |= (T[t](vals[i]) >> k & 1) << b
    return w
def text_of(key, vals):
    vals = iter(vals)
    def put(m):
        v = next(vals); c = m[1]
        return {'P': lambda: PATTERNS[v], 'R': lambda: PRF[v], 'i': lambda: str(v), 'I': lambda: str(v), 't': lambda: str(v), 'c': lambda: 'pn%d' % v,
                'x': lambda: 'xzr' if v == 31 else 'x%d' % v, 'w': lambda: 'wzr' if v == 31 else 'w%d' % v}.get(c, lambda: c + str(v))()
    return re.sub(r'%(.)', put, key[1].rstrip('~'))
def check(job):
    """Encodes random values with the rows alone; returns the rows that LLVM reads back differently."""
    items, seed = job; r = random.Random(seed); words = []; want = []
    for key, f in items:
        base, ties, fields, const, first, _, zr = f
        if any(x[0] in 'LF' for x in fields.values()): continue
        for turn in range(24):
            v = list(first)
            for i, field in fields.items():
                v[i] = some_value(field, r, turn)
                if '%P' in key[1] and re.findall('%(.)', key[1])[i] == 'P' and PATTERNS[v[i]] is None: v[i] = 31
                if '%R' in key[1] and re.findall('%(.)', key[1])[i] == 'R' and PRF[v[i]] is None: v[i] = 0
            for j, (i, d, m) in ties.items(): v[j] = (v[i] + d) % m if m else v[i] + d
            if any(c == 'I' and not x or c in 'xw' and x == 31 and (k not in zr or zr[k] != 'x') for k, (c, x) in enumerate(zip(re.findall('%(.)', key[1]), v))): continue
            if key[0] == 'mov' and key[1].endswith('[%i]') and v[-1] == 0: continue # LLVM writes mov z0.b, b0
            words.append(encode(f, v)); want.append((key, text_of(key, v)))
    a = disassemble(words); b = disassemble(words, '-M', 'no-aliases'); bad = {}
    for w, (key, t), x, y in zip(words, want, a, b):
        t2 = re.sub(r',all$|,mul\*1$|(,0,mul\*vl|,0)(?=\])', '', t); t2 = re.sub(',all$', '', t2)
        if (key[0], t) not in (normal(x), normal(y)) and (key[0], t2) not in (normal(x), normal(y)): bad.setdefault(key, (t, '%08x' % w, x, y))
    return len(words), bad

def main():
    cache = sys.argv[2] if len(sys.argv) > 2 else None
    with multiprocessing.get_context('fork').Pool(6) as pool:
        if cache and os.path.exists(cache):
            for k, v in pickle.load(open(cache, 'rb')).items(): rows[k] = Row(); rows[k].samples = v
        else:
            words = []
            for hi in range(1 << 18):
                for _ in range(3): words.append((hi >> 15) << 29 | 2 << 25 | (hi & 0x7FFF) << 10 | rnd.getrandbits(10))
            for hi in range(1 << 17):
                for _ in range(8): words.append(1 << 31 | (hi >> 15) << 29 | (hi & 0x7FFF) << 10 | rnd.getrandbits(10))
            learn(pool, words); print('shapes', len(rows), file=sys.stderr)
            # instructions with few free bits: where nothing was found yet, all values of the lowest five bits
            holes = [w for w in sorted({w >> 10 for w in words} - seen)]
            words = [h << 10 | at << 5 | k for h in holes for at in (0, rnd.randrange(1, 32)) for k in range(32)]
            print('holes', len(holes), 'new shapes', learn(pool, words), file=sys.stderr)
            for turn in range(4):
                near = {w for r in list(rows.values()) for w in words_near(r, 40)}
                near = [w for w in sorted(near) if w >> 25 & 15 == 2 or w >> 25 & 15 == 0 and w >> 31]
                print('turn', turn, 'words', len(near), 'new shapes', learn(pool, near), file=sys.stderr)
            for turn in range(5):
                learn(pool, sorted({w for r in list(rows.values()) if len(r.samples) < 150 for w in words_near(r, 200) if w >> 25 & 15 in (0, 2)}))
            if cache: pickle.dump({k: r.samples for k, r in rows.items()}, open(cache, 'wb'))
        ok = {}; failed = []
        for key, r in sorted(rows.items()):
            f, lost = fit(r, key[1])
            if f: ok[key] = f
            else: failed.append((key, lost, len(r.samples)))
        # `sp` in the place of a register is that register's 31; a pattern or prefetch can be given as a number
        for (name, pat), f in list(ok.items()):
            for m in re.finditer(r'(?<![a-z])w?sp(?![a-z])', pat):
                other = (name, pat[:m.start()] + ('%w' if m[0] == 'wsp' else '%x') + pat[m.end():])
                if other in ok:
                    ok[other][6][pat[:m.start()].count('%')] = 'n'; ok.pop((name, pat), None)
                    break
            for m in re.finditer('%i', pat):
                for c in 'PR':
                    if (name, pat[:m.start()] + '%' + c + pat[m.end():]) in ok: ok.pop((name, pat), None)
        items = list(ok.items()); n = 0; bad = {}
        for k, b in pool.imap(check, [(p, i) for i, p in enumerate(parts(items, 12))]): n += k; bad.update(b)
    print('fitted', len(ok), 'failed', len(failed), 'unsure', sum(f[5] > 0 for f in ok.values()), 'checked', n, 'rows read back differently', len(bad), file=sys.stderr)
    for k, l, m in failed[:20]: print('  FAILED', *k, l, m, file=sys.stderr)
    for k, b in list(sorted(bad.items()))[:45]: print('  BAD', *k, b[0], b[1], '=', re.sub(r'\s+', ' ', b[2]), file=sys.stderr)
    for key in [k for k in ok if ok[k][5]]: print('  UNSURE', *key, len(rows[key].samples), file=sys.stderr)
    write(ok, sys.argv[1] if len(sys.argv) > 1 else 'sve_table.h')
    sys.exit(bool(bad or failed))

def write(ok, path):
    table = []; index = {}
    def field(x):
        if x not in index: index[x] = len(table); table.append(x)
        return index[x]
    lines = {}
    for (name, pat), f in ok.items():
        base, ties, fields, const, first, _, r31 = f; kinds = re.findall('%(.)', pat); fs = []
        for i, c in enumerate(kinds):
            if i in const: fs.append(field(('#', first[i] & 0xFFFFFFFF, False, '')))
            elif i in ties: fs.append(field(('=', ties[i][0] | (ties[i][1] & 255) << 8 | ties[i][2] << 16, False, '')))
            else:
                t, bits, fixed, signed = fields[i]
                fs.append(field((t, fixed, signed, ''.join(chr(97 + k) + chr(65 + b) for k, b in bits))))
        k = iter(range(len(kinds)))
        def reg(m):
            i = next(k)
            return '%' + (m[1].upper() if m[1] in 'xw' and r31[i] == 'n' else {'x': 'y', 'w': 'u'}[m[1]] if m[1] in 'xw' and r31[i] == 'y' else m[1])
        lines[name, re.sub('%(.)', reg, pat).rstrip('~'), pat.endswith('~'), base] = tuple(fs)
    # rows that differ in the size of the elements only, kept in bits 22 and 23
    merged = {}
    for (name, pat, strided, base), fs in lines.items():
        ks = set(re.findall(r'(?<=\.)[bhsd](?![a-z0-9])', pat)); size = 'bhsd'.index(ks.pop()) if len(ks) == 1 else None
        if size is None or base >> 22 & 3 != size: merged.setdefault((name, pat, strided, base, fs), 0); continue
        g = (name, re.sub(r'(?<=\.)[bhsd](?![a-z0-9])', '@', pat), strided, base & ~(3 << 22), fs)
        merged[g] = merged.get(g, 0) | 1 << size
    out = []
    for (name, pat, strided, base, fs), sizes in merged.items():
        if sizes and not sizes & sizes - 1: # one size alone: written as it is
            k = sizes.bit_length() - 1; pat = pat.replace('@', 'bhsd'[k]); base |= k << 22; sizes = 0
        out.append((name, 2 if '%L' in pat else 1 if '%I' in pat else 0, pat, base, sizes, fs))
    out.sort(); most = max(len(x[5]) for x in out)
    with open(path, 'w') as f:
        f.write("""// MIT License, see LICENSE

// The SVE and SME instructions that Apple's chips have, for gas_asm.cpp. Written by src/tools/gen-a64-sve.py; do not edit.
#pragma once

// A place in the text of an instruction: what is done to its value first, the value's bits that are not in the word (all of
// them, with `sign` up to the sign bit), and pairs of characters: a bit of the value from 'a', its place in the word from 'A'.
struct A64SveField { char how; u32 fixed; bool sign; const char* bits; };
inline constexpr A64SveField a64_sve_fields[] = {
""")
        q = lambda b: b.replace('\\', '\\\\')
        for t, fixed, signed, bits in table: f.write("    {'%s', 0x%x, %s, \"%s\"},\n" % (t, fixed, 'true' if signed else 'false', q(bits)))
        f.write("""};
// %%z %%p %%c (pn) %%x %%w %%s...: registers, with %%y %%u without number 31 and %%X %%W with sp as 31; %%t: the number of a tile;
// %%i %%I: numbers; %%P: vl1, all...; %%R: pldl1keep...; %%L: a logical immediate; %%F: a floating-point one. @: one of `sizes`.
struct A64SveRow { const char* name; const char* text; u32 word; u8 sizes; u8 fields[%d]; };
inline constexpr A64SveRow a64_sve_rows[] = {
""" % most)
        for name, _, pat, base, sizes, fs in out: f.write('    {"%s", "%s", 0x%08X, %d, {%s}},\n' % (name, pat, base, sizes, ', '.join(map(str, fs))))
        f.write('};\n')
    print('rows', len(out), 'fields', len(table), file=sys.stderr)

main()
