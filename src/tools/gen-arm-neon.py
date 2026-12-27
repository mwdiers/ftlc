#!/usr/bin/env python3
# MIT License, see LICENSE
# Copyright (c) 2026 Rysana, Inc.
"""Writes src/rt/prelude/arm_neon.hpp. Needs clang for arm64 and otool (macOS).

    python3 src/tools/gen-arm-neon.py src/rt/prelude/arm_neon.hpp

clang's own header gives the names, prototypes and immediate ranges. clang then compiles one function per intrinsic and
immediate; the machine code is read back as operations on vector values, and the bits that depend on an immediate are
fitted to a formula. Loads, stores and a few scalar intrinsics are written from their names."""
import collections, concurrent.futures as cf, itertools, re, subprocess, sys, tempfile
if len(sys.argv)!=2: sys.exit(__doc__)
OUT=sys.argv[1]; _tmp=tempfile.TemporaryDirectory(); TMP=_tmp.name
CPU=['-target','arm64-apple-macos15','-mcpu=apple-m4']
# needs a feature that no Apple chip has: FP8, LUT, SM3, SM4, FAMINMAX, LRCPC3
SKIP=re.compile(r'mf8|_fpm|luti|vsm[34]|v(amax|amin)q?_|famin|vscale|^v(ldap|stl)1')
def run(*a, inp=None): return subprocess.run(a, input=inp, capture_output=True, text=True)
def decl(x,n,k,vals):
    ps=[];cs=[];j=0
    for i,t in enumerate(x['args']):
        if t is None: cs.append(str(vals[j])); j+=1
        else: ps.append(f"{'uint64x2_t' if t=='poly128_t' and 'reinterpret' not in n else t} a{i}"); cs.append(f'vreinterpretq_p128_u64(a{i})' if t=='poly128_t' and 'reinterpret' not in n else f'a{i}')
    c=f"{n}({', '.join(cs)})"; R=x['ret']
    if R=='poly128_t' and 'reinterpret' not in n: R='uint64x2_t'; c=f'vreinterpretq_u64_p128({c})'
    return f"{R} {k}({', '.join(ps) or 'void'}) {{ {'return ' if R!='void' else ''}{c}; }}"

# ---- names, prototypes and immediate ranges
src='#include <arm_neon.h>\n'
E=run('clang',*CPU,'-E','-P','-x','c','-',inp=src).stdout
D=run('clang',*CPU,'-dM','-E','-x','c','-',inp=src).stdout
I={}  # name -> dict(ret, args=[type or None for immediate or 'ptr'])
for m in re.finditer(r'\n(?:static|extern)[^\n;]*?\)\) ([\w]+(?: ?\*)?) (v\w+)\(([^)]*)\) ?\{',E):
    args=[a.strip() for a in m[3].split(',') if a.strip() and a.strip()!='void']
    I[m[2]]=dict(ret=m[1],args=[re.sub(r'\s*\b__p\d+\w*$','',a).strip() for a in args],macro=False)
for m in re.finditer(r'^#define (v\w+)\(([^)]*)\) (.*)$',D,re.M):
    n,ps,b=m[1],[p.strip() for p in m[2].split(',')],m[3]
    if n in I: continue
    r=re.search(r'\(\{ (\w+) __ret\w*;',b)
    args=[]
    for p in ps:
        t=re.search(r'(\w+) __s\w+ = '+p+r'\b(?!\w)',b); args.append(t[1] if t else 'uint64_t' if n.startswith('vcreate_') else None)
    I[n]=dict(ret=r[1] if r else 'void',args=args,macro=True)
mem={n for n in I if re.match(r'v(ld[1-4]|st[1-4]|ldrq|strq|ldap1|stl1)',n)}
# immediate ranges
def nimm(x): return sum(t is None for t in x['args'])
def errs(lines):
    open(TMP+'/t.c','w').write(src+'\n'.join(lines)+'\n')
    r=run('clang',*CPU,'-O2','-w','-c','-o','/dev/null','-ferror-limit=0','-fno-caret-diagnostics',TMP+'/t.c').stderr
    out=collections.defaultdict(list)
    for m in re.finditer(r'^.*/t\.c:(\d+):\d+: error: (.*)$',r,re.M): out[int(m[1])-2].append(m[2])
    return out
todo=[(n,x) for n,x in I.items() if n not in mem]
e=errs([decl(x,n,f'w{i}',[1]*nimm(x)) for i,(n,x) in enumerate(todo)])
bad={todo[i][0]:v for i,v in e.items() if any('target feature' in s or 'requires' in s for s in v)}
rng={}
for n,x in todo:
    if n not in bad: rng[n]=[None]*nimm(x)
for rnd in (1,0):
    L=[(n,k) for n in rng for k in range(len(rng[n])) if rng[n][k] is None]
    e=errs([decl(I[n],n,f'w{i}',[99999 if j==k else rnd for j in range(len(rng[n]))]) for i,(n,k) in enumerate(L)])
    for i,(n,k) in enumerate(L):
        for s in e.get(i,[]):
            m=re.match(r'argument value 99999 is outside the valid range \[(\d+), (\d+)\]',s)
            if m: rng[n][k]=(int(m[1]),int(m[2]))

# ---- machine code of every intrinsic and immediate
W=[]
for n in rng:
    if SKIP.search(n): continue
    r=rng[n]
    if None in r: sys.exit(f'no range found for {n}')
    if len(r)==0: c=[()]
    elif len(r)==1: c=[(v,) for v in range(r[0][0],r[0][1]+1)]
    else:
        lo=[a for a,b in r]; hi=[b for a,b in r]; c=set()
        for base in (lo,hi):
            for k in range(len(r)):
                for v in range(r[k][0],r[k][1]+1):
                    t=list(base); t[k]=v; c.add(tuple(t))
        c=sorted(c)
    W+=[(n,v) for v in c]
K=8; step=(len(W)+K-1)//K
def one(j):
    L=W[j*step:(j+1)*step]
    gone=set()
    while True:
        open(f'{TMP}/p{j}.c','w').write('#include <arm_neon.h>\n'+'\n'.join('' if i in gone else decl(I[n],n,f'w{i}',v) for i,(n,v) in enumerate(L))+'\n')
        r=subprocess.run(['clang',*CPU,'-O2','-w','-c',f'{TMP}/p{j}.c','-o',f'{TMP}/p{j}.o'],capture_output=True,text=True)
        if not r.returncode: break
        m=re.search(r'In function: w(\d+)',r.stderr) or re.search(r"\bw(\d+)\(",r.stderr)
        if not m or int(m[1]) in gone: return r.stderr[:900]
        gone.add(int(m[1]))
    t=subprocess.run(['otool','-tvj',f'{TMP}/p{j}.o'],capture_output=True,text=True).stdout
    out={};cur=None
    for l in t.split('\n'):
        m=re.match(r'^_w(\d+):',l)
        if m: cur=out.setdefault(L[int(m[1])],[]); continue
        m=re.match(r'^[0-9a-f]{16}\s+([0-9a-f]{8})\s+(.*)$',l)
        if m and cur is not None: cur.append((int(m[1],16),m[2].split(';')[0].strip()))
    return out
R={}
with cf.ThreadPoolExecutor(8) as ex:
    for o in ex.map(one,range(K)):
        if isinstance(o,str): sys.exit(o)
        R.update(o)

# ---- machine code -> operations on values
TIED=re.compile(r'^(mla|mls|fmla|fmls|[us]mlal2?|[us]mlsl2?|sqdml[as]l2?|sqrdml[as]h|bsl|bit|bif|sli|sri|[us]r?sra|[us]abal?2?|[us]adalp|tbx|raddhn2|addhn2|rsubhn2|subhn2|xtn2|[us]qxtn2|sqxtun2|r?shrn2|sqr?shru?n2|uqr?shrn2|fcmla|[us]dot|usdot|sudot|[us]?s?mmla|bfdot|bfmlal[bt]|bfmmla|fmlal2?|fmlsl2?|aes[de]|sha1(c|m|p|su0|su1)|sha256(h|h2|su0|su1)|sha512(h|h2|su0|su1)|suqadd|usqadd|fcvtn2|fcvtxn2|bfcvtn2)$')
SC={'float16_t':2,'float32_t':4,'float64_t':8,'bfloat16_t':2}
class Bad(Exception): pass
def vecn(t):
    m=re.match(r'^(\w+?)(\d+)x(\d+)(?:x(\d))?_t$',t)
    return (int(m[4] or 1),int(m[2])*int(m[3])//8) if m else None
def regs(op):
    return [(m[1],int(m[2])) for m in re.finditer(r'\b([vbhsdqwx])(\d+)\b',op)]
def translate(name,code):
    x=I[name]; env={}; nv=ng=0; j=0
    for i,t in enumerate(x['args']):
        if t is None: continue
        if t in SC: env['v',nv]=f'a{i}'; nv+=1
        elif vecn(t):
            for k in range(vecn(t)[0]): env['v',nv]=f'a{i}.val[{k}]' if vecn(t)[0]>1 else f'a{i}'; nv+=1
        elif t=='poly128_t': env['v',nv]=f'a{i}'; nv+=1
        else: env['x',ng]=f'a{i}'; ng+=1
    ops=[]
    def src(k,n):
        if (k,n) not in env: raise Bad(f'undefined {k}{n}')
        return env[k,n]
    for w,t in code:
        if t.startswith('ret'): break
        mn,_,rest=t.partition('\t') if '\t' in t else t.partition(' ')
        rest=rest.strip(); mb=mn.split('.')[0]; L=regs(rest)
        if mb=='movi': env['v',L[0][1]]=len(ops); ops.append(('k',w&~31,[])); continue
        if not L and mb.endswith('mmla'): L=[('v',w&31),('v',w>>5&31),('v',w>>16&31)]
        if not L: raise Bad(t)
        (dk,d),S=L[0],L[1:]
        g=lambda k:k in 'wx'
        if mn in('mov.16b','mov.8b') or (mn=='fmov' and S and not g(dk) and not g(S[0][0])):
            env['v',d]=src('v',S[0][1]); continue
        if g(dk):
            if len(S)==1 and not g(S[0][0]) and mb in('fmov','mov','umov','smov','fcvtzs','fcvtzu','fcvtas','fcvtau','fcvtms','fcvtmu','fcvtns','fcvtnu','fcvtps','fcvtpu'):
                v=src('v',S[0][1]); assert (w>>5&31)==S[0][1] and (w&31)==d
                env['x',d]=len(ops); ops.append(('g',w&~0x3ff,[v])); continue
            if mb=='sxth': env['x',d]=src('x',S[0][1]); continue
            raise Bad(t)
        if S and g(S[0][0]):
            assert (w>>5&31)==S[0][1] and (w&31)==d
            v=src('x',S[0][1]); base=w&~0x3ff
            if '[' in rest: ops.append(('i',base,[src('v',d),v]))
            else: ops.append(('x',base,[v]))
            env['v',d]=len(ops)-1; continue
        if mb in('tbl','tbx'):
            T=S[:-1]; ix=S[-1]; assert (w>>16&31)==ix[1] and (w>>5&31)==T[0][1]
            s=([src('v',d)] if mb=='tbx' else [])+[src('v',n) for _,n in T]+[src('v',ix[1])]
            ops.append((mb,w&~0x1f03ff,s)); env['v',d]=len(ops)-1; continue
        m=re.match(r'^mov\.[bhsd]$',mn); tied=bool(TIED.match(mb)) or bool(m and re.match(r'v\d+\[',rest))
        if any(k in 'wx' for k,_ in S) or not S or len(S)>3: raise Bad(t)
        if (w&31)!=d or (w>>5&31)!=S[0][1]: raise Bad('fields '+t)
        base=w&~0x3ff
        by_h=False
        if len(S)>=2:
            rm=w>>16&31
            if rm!=S[1][1]:
                if (rm&15)==S[1][1] and '[' in rest: by_h=True
                else: raise Bad('rm '+t)
            # .h[] lanes keep a lane bit above the 4-bit register
            by_h = by_h or ('[' in rest and re.search(r'\[\d\]',rest) and re.match(r'^(\w+)\.(4h|8h)$',mn) is not None and mb!='mov') 
            if '[' in rest and re.match(r'^(fmlal|fmlsl|bfmlal|sqdml|sqdmull|[us]ml|[us]mull)',mb): by_h = by_h or (w>>22&3)==1 or mb.startswith(('fml','bfmlal'))
            if '[' in rest and L[0][0]=='h': by_h=True
            base&=~((15 if by_h else 31)<<16)
        if len(S)==3:
            if (w>>10&31)!=S[2][1]: raise Bad('ra '+t)
            base&=~(31<<10)
        s=([src('v',d)] if tied else [])+[src('v',n) for _,n in S]
        ops.append(('t' if tied else 'v',base,s,by_h) if by_h else ('t' if tied else 'v',base,s)); env['v',d]=len(ops)-1
    r=x['ret']
    if r=='void': raise Bad('void')
    if r in SC: out=[env['v',0]]
    elif vecn(r): out=[env['v',k] for k in range(vecn(r)[0])]
    elif r=='poly128_t': out=[env['v',0]]
    else: out=[src('x',0)]
    # drop unused operations
    use=set(); st=[o for o in out if isinstance(o,int)]
    while st:
        o=st.pop()
        if o in use: continue
        use.add(o); st+=[s for s in ops[o][2] if isinstance(s,int)]
    ren={o:k for k,o in enumerate(sorted(use))}
    ops=[(ops[o][0],ops[o][1],[ren.get(s,s) if isinstance(s,int) else s for s in ops[o][2]])+tuple(ops[o][3:]) for o in sorted(use)]
    return ops,[ren.get(o,o) if isinstance(o,int) else o for o in out]
T={}
for (n,v),code in R.items():
    if n in mem: continue
    try: T[n,v]=translate(n,code)
    except Bad: pass # written by hand below, or reported as missing

# ---- immediates -> formulas
def lh(n): return (n&3)<<20|(n&4)<<9
def ls(n): return (n&1)<<21|(n&2)<<10
FORM=[('0',lambda n:0)]+[(f'+{s}',lambda n,s=s:n<<s) for s in range(5,24)]+[(f'-{s}',lambda n,s=s:-(n<<s)) for s in range(10,24)]+[('lh',lh),('ls',ls)]
def fit(pts):  # [(imms, word)]
    k=len(pts[0][0])
    if k==0: return pts[0][1],[]
    vary=[len({v[i] for v,_ in pts})>1 for i in range(k)]
    def rec(i,ch):
        if i==k:
            base=pts[0][1]-sum(f(v) for (_,f),v in zip(ch,pts[0][0]))
            if base>=0 and all(base+sum(f(x) for (_,f),x in zip(ch,v))==w for v,w in pts): return base,[c[0] for c in ch]
            return None
        for c in (FORM if vary[i] else FORM[:1]):
            # quick check with only this immediate varying
            r=rec(i+1,ch+[c])
            if r: return r
    if k==2:
        # separable: fit each immediate on the points where the other one is fixed
        out=[]
        for i in (0,1):
            g=collections.defaultdict(list)
            for v,w in pts: g[v[1-i]].append(((v[i],),w))
            best=max(g.values(),key=len); r=fit(best)
            if not r: return None
            out.append(r[1][0])
        D=dict(FORM); base=pts[0][1]-sum(D[o](x) for o,x in zip(out,pts[0][0]))
        return (base,out) if all(base+sum(D[o](x) for o,x in zip(out,v))==w for v,w in pts) else None
    return rec(0,[])
G=collections.defaultdict(list)
for (n,v),r in T.items(): G[n].append((v,r))
H={}; FIX={}
for n in I:
    if re.match(r'v(dupd|getq|get)_lane(q)?_([sup]64)$',n): FIX[n]=(0x4E083C00,'+20')
    elif re.match(r'v(dups|getq|get)_lane(q)?_([su]32)$',n): FIX[n]=(0x0E043C00,'+19')
    elif re.match(r'vmul_laneq_f64|vmuld_laneq_f64',n): FIX[n]=(0x5FC09000,'+11')
    elif re.match(r'vmulx_laneq_f64|vmulxd_laneq_f64',n): FIX[n]=(0x7FC09000,'+11')
    elif re.match(r'vmuls_laneq?_f32',n): FIX[n]=(0x5F809000,'ls')
    elif re.match(r'vmulxs_laneq?_f32',n): FIX[n]=(0x7F809000,'ls')
for n in list(FIX):
    if len(rng.get(n,[]))==1 and rng[n][0]==(0,0): del FIX[n]

for n,l in G.items():
    c=collections.Counter(); sh={}
    for v,(ops,out) in l:
        s=(tuple((o[0],tuple(o[2]),len(o)>3) for o in ops),tuple(out)); c[s]+=1; sh.setdefault(s,[]).append((v,[o[1] for o in ops]))
    best=max(c,key=lambda s:(c[s],len(s[0]))); pts=sh[best]
    ws=[fit([(v,w[i]) for v,w in pts]) for i in range(len(best[0]))]
    if None in ws and len(rng[n])==1 and len(pts)>3:
        for a,b in ((1,0),(0,1),(1,1),(0,2),(1,2)):
            q=pts[a:len(pts)-b]; ws=[fit([(v,w[i]) for v,w in q]) for i in range(len(best[0]))]
            if None not in ws: break
    if None in ws and n in FIX: b,f=FIX[n]; ws=[(b,[f])]
    if None in ws: continue
    H[n]=(best,ws)

# ---- the header
MODE={'v':None,'t':3,'x':7,'i':8,'k':9,'tbl':10,'tbx':11}
EL={'s8':('int8',1),'s16':('int16',2),'s32':('int32',4),'s64':('int64',8),'u8':('uint8',1),'u16':('uint16',2),'u32':('uint32',4),'u64':('uint64',8),
    'p8':('poly8',1),'p16':('poly16',2),'p64':('poly64',8),'f16':('float16',2),'f32':('float32',4),'f64':('float64',8),'bf16':('bfloat16',2)}
def vt(t,q,k=1): e,s=EL[t]; return f"{e}x{(16 if q else 8)//s}{'x%d'%k if k>1 else ''}_t"
def et(t): return EL[t][0]+'_t'
def isv(t): return t in SC or bool(re.match(r'^\w+?\d+x\d+(x\d)?_t$',t)) or t=='poly128_t'
FN=[]; M=[]; done=set()
def fn(n,s): FN.append(s); done.add(n)
def mac(n,s): M.append(s); done.add(n)
lg=lambda s:{1:0,2:1,4:2,8:3}[s]
def desc(kind,nops,w,by_h):
    m=MODE[kind] if kind!='v' else {1:1,2:2,3:12}[nops]
    return '0x%X%08X'%(m|(16 if by_h else 0),w)
def immx(f,p,r):
    if f=='lh': return f' + __ftln_lh({p}, {r[1]})'
    if f=='ls': return f' + __ftln_ls({p}, {r[1]})'
    if f=='0': return f' + __ftln_at({p}, {r[0]}, {r[1]}, 0)'
    return f" {f[0]} __ftln_at({p}, {r[0]}, {r[1]}, {f[1:]})"
# instructions that clang spells differently for some immediates
def override(n):
    m=re.match(r'^vext(q?)_(\w+)$',n)
    if m: k=lg(EL[m[2]][1]); return [('v',['a0','a1'],0x6E000000 if m[1] else 0x2E000000,[f'+{11+k}'],0)]
    m=re.match(r'^(?:v(?:dup[hsd])_laneq?|vgetq?_lane|vdup_laneq)_(b?f16|f32|f64)$',n) or re.match(r'^vdup_laneq_([sup]64|f64)$',n)
    if m and not(n.startswith('vdup_laneq') and '64' not in n): k=lg(EL[m[1]][1]); return [('v',['a0'],0x5E000400|1<<(16+k),[f'+{17+k}'],0)]
    m=re.match(r'^vcopy(q?)_lane(q?)_(\w+)$',n)
    if m: k=lg(EL[m[3]][1]); return [('t',['a0','a2'],0x6E000400|1<<(16+k),[f'+{17+k}',f'+{11+k}'],0)]
    m=re.match(r'^vfm([as])([sd]?)_laneq?_(f32|f64)$',n)
    if m and (m[2] or n.endswith('_laneq_f64')):
        b=0x5000 if m[1]=='s' else 0x1000
        return [('t',['a0','a1','a2'],(0x5F800000 if m[3]=='f32' else 0x5FC00000)|b,['ls' if m[3]=='f32' else '+11'],0)]
    m=re.match(r'^vcmla(_rot\d+)?_laneq_f32$',n)
    if m: return [('v',['a2'],0x4E080400,['+20'],0),('t',['a0','a1',0],H[n][1][1][0],['0'],0)]
    return None
def body(n,x):
    o=override(n)
    if o: return o,[len(o)-1]
    (sh,out),ws=H[n]
    return [(k,ops,w[0],w[1],bh) for (k,ops,bh),w in zip(sh,ws)],list(out)
def intr(n):
    x=I[n]; R=x['ret']; ops,out=body(n,x); r=rng[n]
    names='abcdefg'; imn=['n'] if len(r)==1 else ['l','m']
    P=[];A={};D=[];k=j=0
    for i,t in enumerate(x['args']):
        if t is None: P.append((None,imn[j])); j+=1
        else: A[f'a{i}']=names[k]; P.append((t,names[k])); k+=1
    pre='__' if x['macro'] and r else ''
    isarg={f'a{i}':t for i,t in enumerate(x['args']) if t}
    def ref(s):
        if isinstance(s,int): return f'&{pre}t{s}'
        b=s.split('.')[0]; v=pre+A[b]+s[len(b):]
        return '&'+v if isv(isarg[b]) else v
    used=[False]*len(r)
    def d(o,last):
        kd,so,w,f,bh=o; s=desc(kd,len(so),w,bh) if kd!='g' else '0x%08X'%w
        for q,ff in enumerate(f):
            if ff!='0': s+=immx(ff,imn[q],r[q]); used[q]=True
        if last:
            for q in range(len(r)):
                if not used[q]: s+=immx('0',imn[q],r[q])
        return s
    lines=[]; res=None
    if len(ops)==1 and ops[0][0]!='g' and out==[0]: # a single instruction
        o=ops[0]; dd=d(o,True); oo=', '.join(ref(s) for s in o[1])
        nv=len(A)
        if pre: mac(n,f"#define {n}({', '.join(p for _,p in P)}) __ftln_{nv}({R}, {', '.join(t for t,_ in P if t)}, {', '.join(p for t,p in P if t)}, {dd}, {oo})")
        else: fn(n,f"__FTLN_{nv}({n}, {R}, {', '.join(t for t,_ in P)}, {dd}, {oo})")
        return
    if not ops and len(out)==1 and not r and isv(R) and '[' not in str(out[0]):
        fn(n,f"__FTLN_1({n}, {R}, {P[0][0]}, 0, {ref(out[0])})") if len(P)==1 else fn(n,f"inline {R} {n}({', '.join(t+' '+p for t,p in P)}) {{ __FTLN_R({R}, 0, {ref(out[0])}) }}"); return
    if not ops and r and len(out)==1:
        t=len([1 for q in P if q[0]]); mac(n,f"#define {n}({', '.join(p for _,p in P)}) __ftln_{t}({R}, {', '.join(t for t,_ in P if t)}, {', '.join(p for t,p in P if t)}, 0{''.join(immx('0',imn[q],r[q]) for q in range(len(r)))}, {ref(out[0])})"); return
    # several instructions
    s=''
    tuple_=re.match(r'^\w+x\d+x(\d)_t$',R)
    for i,o in enumerate(ops):
        last=i==len(ops)-1; dd=d(o,last)
        oo=', '.join(ref(q) for q in o[1])
        if o[0]=='k': # movi.8b: a duplicated constant, which the back end turns into it again
            assert o[2]&~0x703e0==0x0F00E400, hex(o[2])
            dd='0x70E010C00'; oo=str((o[2]>>16&7)<<5|(o[2]>>5&31))
        if o[0]=='g':
            assert out==[i] and last; res=f'({R})__builtin_ftl_vng({dd}, {oo})'; break
        if tuple_: 
            assert out[i]==i; s+=f'__builtin_ftl_vn({dd}, &{pre}r.val[{i}], {oo}); '
        elif out==[i]: s+=f'__builtin_ftl_vn({dd}, &{pre}r, {oo}); '
        else: s+=f'__FTLN_T({pre}t{i}, {dd}{", "+oo if oo else ""}) ' if not pre else f'__ftln_t(__t{i}, {dd}{", "+oo if oo else ""}) '
    if res is None: s=f'{R} {pre}r; '+s; res=pre+'r'
    if pre: mac(n,f"#define {n}({', '.join(p for _,p in P)}) ({{ {' '.join(f'{t} __{p} = ({p});' for t,p in P if t)} {s}{res}; }})")
    else: fn(n,f"inline {R} {n}({', '.join(t+' '+p for t,p in P)}) {{ {s}return {res}; }}")
CO={'eq':'==','ge':'>=','gt':'>','le':'<=','lt':'<'}
def manual(n):
    x=I[n]; R=x['ret']; a=[t for t in x['args'] if t]
    m=re.match(r'^vc(eq|ge|gt|le|lt)(z?)([sd])_(\w+)$',n)
    if m:
        z=m[2]; return fn(n,f"inline {R} {n}({a[0]} a{'' if z else ', '+a[1]+' b'}) {{ return ({R})-({R})(a {CO[m[1]]} {'0' if z else 'b'}); }}")
    if n.startswith('vtstd'): return fn(n,f"inline {R} {n}({a[0]} a, {a[1]} b) {{ return ({R})-({R})((a & b) != 0); }}")
    m=re.match(r'^v(add|sub)d_',n)
    if m: return fn(n,f"inline {R} {n}({a[0]} a, {a[1]} b) {{ return ({R})((uint64_t)a {'+' if m[1]=='add' else '-'} (uint64_t)b); }}")
    if n=='vnegd_s64': return fn(n,"inline int64_t vnegd_s64(int64_t a) { return (int64_t)(0 - (uint64_t)a); }")
    if n=='vcvtah_f32_bf16': return fn(n,"__FTLN_1(vcvtah_f32_bf16, float32_t, bfloat16_t, 0x15F505400, &a)")
    m=re.match(r'^v(shl|shr|sra|rsra)d_n_([su]64)$',n); t=m[2]
    if m[1]=='shl': return mac(n,f"#define {n}(a, n) (({R})((uint64_t)(a) << __builtin_ftl_vnimm((n), 0, 63)))")
    if m[1]=='shr':
        if t=='s64': return mac(n,f"#define {n}(a, n) ((int64_t)(a) >> (__builtin_ftl_vnimm((n), 1, 64) == 64 ? 63 : (n)))")
        return mac(n,f"#define {n}(a, n) ((uint64_t)(a) >> (__builtin_ftl_vnimm((n), 1, 64) - 1) >> 1)")
    return mac(n,f"#define {n}(a, b, n) vaddd_{t}((a), v{'r' if m[1]=='rsra' else ''}shrd_n_{t}((b), n))")
def memory():
    ld=[0,0,0x0C408000,0x0C404000,0x0C400000]
    for t,(e,s) in EL.items():
        for q in (0,1):
            Q='q' if q else ''; V=vt(t,q); E=et(t); one=s==8 and not q
            fn(f'vld1{Q}_{t}',f"__FTLN_LD(vld1{Q}_{t}, {V}, {E})"); fn(f'vst1{Q}_{t}',f"__FTLN_ST(vst1{Q}_{t}, {V}, {E})")
            fn(f'vld1{Q}_dup_{t}',f"inline {V} vld1{Q}_dup_{t}(const {E}* p) {{ return vdup{Q}_n_{t}(*p); }}")
            mac(f'vld1{Q}_lane_{t}',f"#define vld1{Q}_lane_{t}(p, v, n) ({{ const {E}* __p = (p); {V} __v = (v); vset{Q}_lane_{t}(*__p, __v, n); }})")
            mac(f'vst1{Q}_lane_{t}',f"#define vst1{Q}_lane_{t}(p, v, n) ({{ {E}* __p = (p); {V} __v = (v); *__p = vget{Q}_lane_{t}(__v, n); (void)0; }})")
            for c in (2,3,4):
                U=vt(t,q,c)
                fn(f'vld1{Q}_{t}_x{c}',f"__FTLN_LD(vld1{Q}_{t}_x{c}, {U}, {E})"); fn(f'vst1{Q}_{t}_x{c}',f"__FTLN_ST(vst1{Q}_{t}_x{c}, {U}, {E})")
                if one: fn(f'vld{c}_{t}',f"__FTLN_LD(vld{c}_{t}, {U}, {E})"); fn(f'vst{c}_{t}',f"__FTLN_ST(vst{c}_{t}, {U}, {E})")
                else:
                    w=ld[c]|q<<30|lg(s)<<10
                    fn(f'vld{c}{Q}_{t}',f"__FTLN_LDN(vld{c}{Q}_{t}, {U}, {E}, 0x{c}1{w:08X})"); fn(f'vst{c}{Q}_{t}',f"__FTLN_STN(vst{c}{Q}_{t}, {U}, {E}, 0x{c}3{w&~0x400000:08X})")
                fn(f'vld{c}{Q}_dup_{t}',f"inline {U} vld{c}{Q}_dup_{t}(const {E}* p) {{ {U} r; "+' '.join(f'r.val[{k}] = vdup{Q}_n_{t}(p[{k}]);' for k in range(c))+' return r; }')
                mac(f'vld{c}{Q}_lane_{t}',f"#define vld{c}{Q}_lane_{t}(p, v, n) ({{ const {E}* __p = (p); {U} __v = (v); "+' '.join(f'__v.val[{k}] = vset{Q}_lane_{t}(__p[{k}], __v.val[{k}], n);' for k in range(c))+' __v; })')
                mac(f'vst{c}{Q}_lane_{t}',f"#define vst{c}{Q}_lane_{t}(p, v, n) ({{ {E}* __p = (p); {U} __v = (v); "+' '.join(f'__p[{k}] = vget{Q}_lane_{t}(__v.val[{k}], n);' for k in range(c))+' (void)0; })')
    fn('vldrq_p128',"__FTLN_LD(vldrq_p128, poly128_t, poly128_t)"); fn('vstrq_p128',"__FTLN_ST(vstrq_p128, poly128_t, poly128_t)")
rest=[]
for n in I:
    if SKIP.search(n) or n in mem: continue
    if n in ('vreinterpretq_f16_bf16','vreinterpret_f16_bf16','vreinterpretq_bf16_f16','vreinterpret_bf16_f16') or 'p128' in n and 'reinterpret' in n:
        fn(n,f"__FTLN_1({n}, {I[n]['ret']}, {I[n]['args'][0]}, 0, &a)"); continue
    if n in H and not re.match(r'^v(shl|shr|sra|rsra)d_n_[su]64$',n) or override(n): intr(n)
    else: rest.append(n)
for n in rest: manual(n)
memory()
miss=[n for n in I if n not in done and not SKIP.search(n)]
if miss: sys.exit(f'no definition for {miss}')
TY=[]
for t,(e,s) in EL.items():
    for q in (0,1): b=16 if q else 8; TY.append(f"typedef struct {vt(t,q)} {{ _Alignas({b}) {et(t)} __ftl_v[{b//s}]; }} {vt(t,q)};")
for t in EL:
    for q in (0,1): TY.append(' '.join(f"typedef struct {vt(t,q,c)} {{ {vt(t,q)} val[{c}]; }} {vt(t,q,c)};" for c in (2,3,4)))
HEAD='''// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

// Written by src/tools/gen-arm-neon.py: change that instead of this file.
//
// Each intrinsic is one or more calls of __builtin_ftl_vn(operation, &result, operands...). The low 32 bits of the
// operation are the instruction with its register fields zero, bits 32-35 say how the operands fill them (see
// NeonForm in src/ir/ir.h; 0 copies), and bit 36 keeps the second source in v0-v15. __builtin_ftl_vng returns a
// general register instead. An operand passed by address is read, and a result is written, in its own size.

//@section-c arm_neon.h
#if defined(__aarch64__)
#include <stdint.h>

void __builtin_ftl_vn(long op, ...);
unsigned long long __builtin_ftl_vng(long op, ...);
long __builtin_ftl_vnimm(long n, long lo, long hi);
void __builtin_ftl_vnld(long op, void* r, const void* p);
void __builtin_ftl_vnst(long op, void* p, const void* v);

typedef uint8_t poly8_t;
typedef uint16_t poly16_t;
typedef uint64_t poly64_t;
typedef unsigned __int128 poly128_t;
typedef _Float16 float16_t;
typedef float float32_t;
typedef double float64_t;
typedef __bf16 bfloat16_t;
typedef struct __ftl_nv128 { _Alignas(16) unsigned long long __ftl_v[2]; } __ftl_nv128;
'''
HELP='''
#define __ftln_at(n, lo, hi, s) (__builtin_ftl_vnimm((n), (lo), (hi)) << (s))
#define __ftln_lh(n, hi) ((__builtin_ftl_vnimm((n), 0, (hi)) & 3) << 20 | (__builtin_ftl_vnimm((n), 0, (hi)) & 4) << 9)
#define __ftln_ls(n, hi) ((__builtin_ftl_vnimm((n), 0, (hi)) & 1) << 21 | (__builtin_ftl_vnimm((n), 0, (hi)) & 2) << 10)
#define __ftln_t(t, op, ...) __ftl_nv128 t; __builtin_ftl_vn(op, &t, __VA_ARGS__);
#define __ftln_1(R, A, a, op, ...) ({ A __a = (a); R __r; __builtin_ftl_vn(op, &__r, __VA_ARGS__); __r; })
#define __ftln_2(R, A, B, a, b, op, ...) ({ A __a = (a); B __b = (b); R __r; __builtin_ftl_vn(op, &__r, __VA_ARGS__); __r; })
#define __ftln_3(R, A, B, C, a, b, c, op, ...) ({ A __a = (a); B __b = (b); C __c = (c); R __r; __builtin_ftl_vn(op, &__r, __VA_ARGS__); __r; })
#define __FTLN_R(R, op, ...) R r; __builtin_ftl_vn(op, &r, __VA_ARGS__); return r;
#define __FTLN_1(name, R, A, op, ...) inline R name(A a) { __FTLN_R(R, op, __VA_ARGS__) }
#define __FTLN_2(name, R, A, B, op, ...) inline R name(A a, B b) { __FTLN_R(R, op, __VA_ARGS__) }
#define __FTLN_3(name, R, A, B, C, op, ...) inline R name(A a, B b, C c) { __FTLN_R(R, op, __VA_ARGS__) }
#define __FTLN_LD(name, V, E) inline V name(const E* p) { V r; __builtin_memcpy(&r, p, sizeof(V)); return r; }
#define __FTLN_ST(name, V, E) inline void name(E* p, V v) { __builtin_memcpy(p, &v, sizeof(V)); }
#define __FTLN_LDN(name, V, E, op) inline V name(const E* p) { V r; __builtin_ftl_vnld(op, &r, p); return r; }
#define __FTLN_STN(name, V, E, op) inline void name(E* p, V v) { __builtin_ftl_vnst(op, p, &v); }
'''
key=lambda s: re.search(r'\bv(?!oid)[a-z]\w*(?=[(,])',s)[0]
def order(s): # the functions that others call come first
    n=key(s); return (0 if re.match(r'v(dupq?_n|setq|get)',n) else 1,n)
FN.sort(key=order); M.sort(key=lambda s:key(s))
txt=HEAD+'\n'.join(TY)+'\n'+HELP+'\n'+'\n'.join(FN).replace('__FTLN_T(','__ftln_t(')+'\n\n'+'\n'.join(M)+'\n#endif\n'
open(OUT,'w').write(txt); print(len(FN),'functions',len(M),'macros',len(txt),'bytes')
