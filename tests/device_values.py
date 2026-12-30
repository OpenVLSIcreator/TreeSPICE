#!/usr/bin/env python3
"""Devices' operating values against ngspice 47, over regions, n and p, m and nf, source and drain exchanged.
Per model, three things: @device[name] in treespice's raw file is ngspice's (its names, its signs) for .op, .dc and .tran; the common
values of .options savedevices are what ngspice's own terminals say of the device: their currents, those currents' central differences over
1 mV of each terminal (conductances) and .ac with one terminal driven at a time (capacitances); and what a device has not is refused.
ngspice's own gm, gds and gmb leave its currents' slopes at some biases (levels 1 to 3 with the body forward or below threshold): there
the slope is what must be met, and the line says how many times.
    python3 tests/device_values.py [-v] [-k substr] [--treespice build/treespice]"""
import argparse, math, os, re, shutil, struct, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--treespice", default=os.path.join(ROOT, "build", "treespice"))
ap.add_argument("--ngspice", default="ngspice")
ap.add_argument("-k", default="")
ap.add_argument("-v", action="store_true")
A = ap.parse_args()
OSDI = os.environ.get("TREESPICE_OSDI_PATH") or os.path.join(ROOT, "datasets", "osdi")
REL, F, H = 1e-3, 1e5, 5e-4  # the tolerance of every value; the .ac frequency; the differences' half step

MOS1 = "id is ib ibd ibs vgs vds vbs vbd von vdsat gm gds gmb gmbs gbd gbs cbd cbs cgs cgd cgb p".split()
BSIM = "id ibd ibs vgs vds vbs vth vdsat gm gds gmbs gbd gbs capbd capbs cgg cgs cgd cdg cdd cds cbg cbd cbs".split()
BSIM4 = BSIM + "cgb cdb csg css csd csb cbb igidl igisl isub igs igd igb igcs igcd qg qd qb qs".split()
PSP = "ids ide ige ise ibe idb ijs ijd vds vgs vsb vto vts vth vgt vdss vsat gm gmb gds cdd cdg cds cgd cgg cgs cgb csd csg css cbb cgsol cgdol cjs cjd weff leff beff fug rout tk sid".split()
CMG = "WEFF LEFF IDS IGIDL IGISL IJSB IJDB ISUB BETA VTH VDSSAT VFB GM GDS GMBS QGI QG QD QS QB CGGI CGSI CGDI CGG CGS CGD CDG CDD CSS CGSEXT CGDEXT CJST CJDT RSGEO RDGEO".lower().split()
CMG111 = CMG + "vdseff igs igd t_total_k".split()
BJT = "ic ib ie vbe vbc gm gpi gmu gx go cpi cmu cbx csub p".split()
JFET = "vgs vgd id is gm gds ggs ggd".split()
DIODE = "vd id gd cd p".split()

# biases of an n device (d g s b); a p one takes their negatives
def mos(vdd, von): return [(vdd, 0, 0, 0), (vdd, von - .1, 0, 0), (.05, vdd, 0, 0), (vdd, von + .25, 0, 0), (vdd, vdd, 0, 0), (.6 * vdd, vdd, .1, -.2),
                           (0, vdd, vdd, 0), (0, von + .25, vdd, -.1), (.1, vdd, .15, 0), (vdd / 2, von + .1, 0, .3)]
LEVEL1 = "vto=0.7 kp=5e-5 gamma=0.45 phi=0.7 lambda=0.03 tox=20n cgso=2e-10 cgdo=1e-10 cgbo=1e-10 cj=3e-4 cjsw=2e-10 is=1e-14"
def p(card): return card.replace("vto=0.7", "vto=-0.7").replace("vth0=0.4", "vth0=-0.4")
B4 = "level=54 version=4.8 toxe=2n vth0=0.4 u0=0.04 k1=0.5 k2=-0.02 cgso=2e-10 cgdo=2e-10 cjs=1e-3 cjd=1e-3 cjsws=1e-10 cjswd=1e-10 agidl=1e-10 alpha0=1e-6 beta0=20 igcmod=1 igbmod=1 pigcd=1"
B3 = "level=49 version=3.3 tox=4n vth0=0.4 u0=400 k1=0.5 k2=-0.02 cgso=2e-10 cgdo=2e-10 cj=1e-3 cjsw=1e-10"
CASES = []  # (name, ngspice cards, treespice cards, elements: [(line with {n} and nodes d g s b, name in ngspice, sign)], biases, @names, kind)
def case(name, cards, elements, biases, names, kind="mos", ts=None): CASES.append((name, cards, ts or cards, elements, biases, names, kind))
for lv, extra in ((1, ""), (2, "nsub=1e16 ucrit=1e5 uexp=0.1 vmax=5e4 xj=0.2u"), (3, "nsub=1e16 theta=0.1 eta=0.1 vmax=1e5 kappa=0.5 xj=0.2u"), (6, "")):
    base = LEVEL1.replace("kp=5e-5", "kc=5e-5" if lv == 6 else "kp=5e-5").replace("lambda=0.03", "" if lv == 3 else "lambda=0.03")
    case(f"mos{lv}", f".model n nmos level={lv} {base} {extra}\n.model p pmos level={lv} {p(base)} {extra}",
         [(f"m{{n}} d g s b {t} w=10u l=2u ad=20p as=20p pd=24u ps=24u m={1 if lv == 6 else 3}", "m{n}", s) for t, s in (("n", 1), ("p", -1))],
         [b[:3] + (b[3] or -.05,) for b in mos(3, .7)],  # the body off 0 V, where level 2's current has a corner
         [x for x in MOS1 if lv != 6 or x != "cgd"])  # ngspice's level 6: @cgd with the source's overlap, no capacitance in .ac
for name, card, names in (("bsim4", B4, BSIM4), ("bsim3", B3, BSIM)):
    case(name, f".model n nmos {card}\n.model p pmos {p(card)}",
         [(f"m{{n}} d g s b {t} w=2u l=0.2u ad=1p as=1p pd=3u ps=3u" + x, "m{n}", s) for t, s in (("n", 1), ("p", -1)) for x in (("", " nf=2 m=3") if name == "bsim4" else ("", " m=3"))],
         mos(1.2, .4), names)
IHP = "pdk/ihp/ihp-sg13g2/libs.tech/ngspice/models"
for v, vdd, von, size in (("lv", 1.2, .35, "w=2u l=0.13u"), ("hv", 3.3, .6, "w=5u l=0.45u")):
    case(f"psp-{v}", f".osdi psp103.osdi\n.lib {IHP}/cornerMOS{v}.lib mos_tt",
         [(f"x{{n}} d g s b sg13_{v}_{t}mos {size}" + x, f"n.x{{n}}.nsg13_{v}_{t}mos", s) for t, s in (("n", 1), ("p", -1)) for x in ("", " ng=2 m=3")], mos(vdd, von), PSP)
for name, lib, module, typ in (("bsimcmg107", "bsimcmg107.osdi", "bsimcmg", "devtype"), ("bsimcmg111", "bsimcmg.osdi", "bsimcmg_va", "type")):
    case(name, f".osdi {lib}\n.model nn {module} {typ}=1\n.model np {module} {typ}=0",
         [(f"n{{n}} d g s b {t} l=20n nfin=4 m=2", "n{n}", s) for t, s in (("nn", 1), ("np", -1))], mos(.8, .3), CMG if name.endswith("7") else CMG111)
Q = "is=1e-16 bf=120 br=2 nf=1 vaf=60 var=20 ikf=10m ise=1e-15 ne=1.8 rb=80 re=2 rc=15 cje=0.5p cjc=0.2p cjs=0.3p mjs=0.4 tf=15p tr=1n xcjc=0.7"
QB = [(2, .55, 0, 0), (2, .7, 0, 0), (2, .82, 0, 0), (.1, .75, 0, 0), (0, -.5, 0, -1), (0, .65, 1.5, 0), (3, .75, .1, -.5)]
case("bjt", f".model n npn {Q}\n.model p pnp {Q}", [(f"q{{n}} d g s b {t} m=2", "q{n}", s) for t, s in (("n", 1), ("p", -1))], QB, BJT, "bjt")
case("diode", ".model n d is=1e-14 n=1.05 rs=5 cjo=1p vj=0.8 m=0.4 tt=2n bv=8 ibv=1u", [("d{n} d s n area=2\nrg{n} g 0 1k\nrb{n} b 0 1k", "d{n}", 1)],
     [(v, 0, 0, 0) for v in (-8.05, -3, -.2, .3, .6, .75, .9)], DIODE, "diode")
J = "beta=2e-4 lambda=0.02 cgs=1p cgd=0.5p pb=0.9 is=1e-14 b=0.8"
case("jfet", f".model n njf vto=-2 {J}\n.model p pjf vto=-2 {J}", [(f"j{{n}} d g s {t} area=2\nrb{{n}} b 0 1k", "j{n}", s) for t, s in (("n", 1), ("p", -1))],
     [(5, -3, 0, 0), (5, -1, 0, 0), (.2, 0, 0, 0), (0, -4, 3, 0), (3, .3, 0, 0)], JFET, "jfet")


def raw(path):
    """[{name, options, vars, rows}] of a binary raw file"""
    data, plots, at = open(path, "rb").read(), [], 0
    while at < len(data):
        h, opts = {}, {}
        while True:
            end = data.index(b"\n", at); line = data[at:end].decode(); at = end + 1
            if line.startswith("Variables:"): break
            k, _, v = line.partition(":")
            if k == "Option": a, _, b = v.partition("="); opts[a.strip()] = b.strip()
            h[k.strip()] = v.strip()
        nv, n, cx, names = int(h["No. Variables"]), int(h["No. Points"]), "complex" in h["Flags"], []
        for _ in range(nv):
            end = data.index(b"\n", at); names.append(re.sub(r"^[iv]\((@.*)\)$", r"\1", data[at:end].decode().split()[1].lower())); at = end + 1
        at = data.index(b"\n", at) + 1
        w = nv * (2 if cx else 1)
        rows = []
        for _ in range(n):
            f = struct.unpack_from(f"<{w}d", data, at); at += 8 * w
            rows.append([complex(f[2 * k], f[2 * k + 1]) for k in range(nv)] if cx else list(f))
        plots.append({"name": h["Plotname"], "options": opts, "vars": names, "rows": rows})
    return plots

def run(cmd, tmp):
    env = dict(os.environ, TREESPICE_OSDI_PATH=OSDI)
    r = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, errors="replace", env=env)
    return r.returncode, r.stdout + r.stderr

def ng(tmp, title, cards, body, control):
    libs = []
    for c in [l for l in cards.splitlines() if l.startswith(".osdi")]:
        lib = c.split()[1]; src = next(os.path.join(d, lib) for d in OSDI.split(":") if os.path.exists(os.path.join(d, lib)))
        shutil.copy(src, os.path.join(tmp, lib)); libs.append(f"pre_osdi {tmp}/{lib}")
    cards = "\n".join(l for l in cards.splitlines() if not l.startswith(".osdi")).replace("pdk/", f"{tmp}/pdk/")
    open(f"{tmp}/ng.cir", "w").write("\n".join([title, cards, body, ".control", *libs, "set filetype=binary", *control, "quit", ".endc", ".end", ""]))
    code, out = run([A.ngspice, "-b", "ng.cir"], tmp)
    return out

worst, bad, count, sloped = {}, [], 0, {}
def neg(x): return None if x is None else -x
def near(what, got, want, floor, rel=REL, slope=None):
    global count
    count += 1
    if slope is not None and abs(got - want) > max(rel * abs(want), floor):  # ngspice's own value is not its currents' slope
        sloped[what.split()[0]] = sloped.get(what.split()[0], 0) + 1
        want = slope
    err = abs(got - want) / max(abs(want), floor / rel) if math.isfinite(got) else math.inf
    if err > rel: bad.append((what, got, want))
    fam = what.split()[0]
    if err > worst.get(fam, (0,))[0]: worst[fam] = (err, what, got, want)

# what is too small to say anything: a difference below this passes (a KCL tolerance, gmin; 1e-4 of the largest capacitance of any of the devices)
def floor(name, vals, cap, kind):
    big = max((abs(v) for v in vals), default=0)
    c = name[0]
    return {"v": 1e-6, "i": 2e-11 if kind in ("bjt", "jfet") else 2e-12,  # ngspice puts gmin on each of the m, treespice one on the device
             "g": 1e-11, "c": 1e-20, "q": 1e-20, "p": 1e-11}.get(c, 0) + (1e-4 * cap if c == "c" else 1e-9 * big)

def check(tmp, name, cards, tcards, elements, biases, names, kind):
    title, tol = f"{name} operating values", ".options reltol=1e-6 abstol=1e-15 vntol=1e-9"
    one, four, steps, saves, who = [], [], [], [], []
    k = 0
    for line, ngname, sign in elements:
        for bias in biases:
            v = [sign * x for x in bias]
            for c in range(13):  # copy 0: the operating point; 1 to 4: a terminal driven; then each terminal up and down by H
                tag = f"{k}{'odgsb'[c]}" if c < 5 else f"{k}{'dgsb'[(c - 5) // 2]}{'pm'[(c - 5) % 2]}"
                u = [x + (H if c % 2 else -H) * (c > 4 and i == (c - 5) // 2) for i, x in enumerate(v)]
                net = {t: f"{t}{tag}" for t in "dgsb"}
                el = "\n".join(" ".join([w[0].format(n=tag)] + [net.get(x, x) for x in w[1:]]) for w in (l.split() for l in line.split("\n")))
                src = "\n".join(f"v{t}{tag} {net[t]} 0 dc {u[i]!r}" + (" ac 1" if c == i + 1 else "") for i, t in enumerate("dgsb"))
                if c == 0: one += [el, src]
                (four if c < 5 else steps).extend([el, src])
            me = ngname.format(n=f"{k}o")
            who.append((k, me, sign, v))
            saves += [f"@{me}[{x}]" for x in names]
            k += 1
    log = ng(tmp, title, cards, "\n".join(four + [tol]), [f"save {' '.join(saves[i:i + 40])}" for i in range(0, len(saves), 40)] + ["save all", "op", "write op.raw", f"ac lin 1 {F} {F}", "write ac.raw"])
    if not os.path.exists(f"{tmp}/ac.raw"): sys.exit(f"{name}: ngspice failed\n{log[-2000:]}")
    op, ac = raw(f"{tmp}/op.raw")[0], raw(f"{tmp}/ac.raw")[0]
    want = dict(zip(op["vars"], op["rows"][0]))
    y = dict(zip(ac["vars"], ac["rows"][0]))
    log = ng(tmp, title, cards, "\n".join(steps + [tol]), ["op", "write fd.raw"])
    if not os.path.exists(f"{tmp}/fd.raw"): sys.exit(f"{name}: ngspice failed\n{log[-2000:]}")
    fd = raw(f"{tmp}/fd.raw")[0]
    fd = dict(zip(fd["vars"], fd["rows"][0]))
    # ngspice writes i(vd0o) as vd0o#branch or i(vd0o)
    amp = lambda d, v: d[f"i({v})"] if f"i({v})" in d else d[f"{v}#branch"]
    open(f"{tmp}/ts.cir", "w").write("\n".join([title, tcards, *one, tol + " savedevices"] + [".save " + " ".join(saves[i:i + 20]) for i in range(0, len(saves), 20)] + [".op", ".end", ""]))
    code, log = run([A.treespice, "--cpu", "-r", "ts.raw", "ts.cir"], tmp)
    if code: sys.exit(f"{name}: treespice failed\n{log[-2000:]}")
    plots = raw(f"{tmp}/ts.raw")
    got = dict(zip(plots[0]["vars"], plots[0]["rows"][0]))
    table = next(p for p in plots if p["name"] == "Device Operating Points: " + kind)
    rows = {table["options"][f"device{int(r[0])}"]: dict(zip(table["vars"], r)) for r in table["rows"]}
    slope = lambda k, a, b: -(amp(fd, f"v{a}{k}{b}p") - amp(fd, f"v{a}{k}{b}m")) / (2 * H)  # of the current into a, by b's voltage
    cap = max(abs(want.get(f"@{me}[{x}]", 0)) for x in names if x[0] == "c" and x != "charge" for _, me, _, _ in who) if any(x[0] == "c" for x in names) else 0
    for x in names:
        vals = [want.get(f"@{me}[{x}]", 0) for _, me, _, _ in who]
        for k, me, sign, v in who:
            D = "s" if sign * (v[0] - v[2]) < 0 else "d"
            by = {"gm": "g", "gds": D, "gmb": "b", "gmbs": "b"}.get(x) if name.startswith("mos") else None
            w = want[f"@{me}[{x}]"]
            if name.startswith("bsimcmg"):  # ngspice gives a compiled model's values for one of the m = 2 parallel devices (its terminals carry both)
                w *= 2 if x[0] in "igcq" or x == "beta" else 0.5 if x[0] == "r" else 1
            if x == "p" and kind != "diode":  # ngspice's multiplies a p device's currents, turned round, by the voltages as they are
                w = sum(-amp(want, f"v{t}{k}o") * v["dgsb".index(t)] for t in ("dgs" if kind == "jfet" else "dgsb"))
            near(f"{name} @{me}[{x}] at d g s b = {v}", got[f"@{me}[{x}]"], w, floor(x, vals, cap, kind), slope=by and slope(k, D, by))
    pins = {"mos": "dgsb", "jfet": "dgs", "bjt": "dgsb", "diode": "ds"}[kind]
    for k, me, sign, v in who:
        r = rows[me]
        i = {t: -amp(want, f"v{t}{k}o") for t in pins}  # into the terminal
        G = {(a, b): slope(k, a, b) for a in pins for b in pins}
        if name.startswith("bsimcmg"):  # ngspice solves its internal nodes to 1e-13 A or so, which 1 mV turns into 1e-10 S: .ac's instead
            G = {(a, b): -amp(y, f"v{a}{k}{b}").real for a in pins for b in pins}
        C = {(a, b): -amp(y, f"v{a}{k}{b}").imag / (2 * math.pi * F) for a in pins for b in pins}
        if name == "mos6": C = {(a, b): None for a in pins for b in pins}
        g0, c0 = 1e-11 + 1e-6 * max(map(abs, G.values())), 1e-19 + 1e-4 * max(abs(c or 0) for c in C.values())
        at = f"at d g s b = {v}"
        def is_(n, w, fl):
            if w is not None: near(f"{name} {me} {n} {at} (savedevices)", r[n], w, fl)
        if kind in ("mos", "jfet"):
            rev = sign * (v[0] - v[2]) < 0
            D, S = ("s", "d") if rev else ("d", "s")
            i0 = (2e-11 if kind in ("bjt", "jfet") else 3e-12) + 1e-9 * max(map(abs, i.values()))
            is_("type", sign, 1e-9); is_("rev", float(rev), 1e-9)
            is_("id", sign * i["d"], i0); is_("is", sign * i["s"], i0); is_("ig", sign * i["g"], i0)
            is_("vgs", sign * (v[1] - v[2]), 1e-6); is_("vds", sign * (v[0] - v[2]), 1e-6)
            is_("gm", G[D, "g"], g0); is_("gds", G[D, D], g0)
            is_("cgg", C["g", "g"], c0); is_("cgs", neg(C["g", S]), c0); is_("cgd", neg(C["g", D]), c0); is_("cdd", C[D, D], c0); is_("css", C[S, S], c0)
            if kind == "mos": is_("ib", sign * i["b"], i0); is_("gmb", G[D, "b"], g0); is_("cgb", neg(C["g", "b"]), c0); is_("cdb", neg(C[D, "b"]), c0); is_("csb", neg(C[S, "b"]), c0)
        elif kind == "bjt":  # d g s b are c b e s
            i0 = (2e-11 if kind in ("bjt", "jfet") else 3e-12) + 1e-9 * max(map(abs, i.values()))
            for n, t in (("ic", "d"), ("ib", "g"), ("ie", "s"), ("is", "b")): is_(n, sign * i[t], i0)
            is_("gm", G["d", "g"], g0); is_("go", G["d", "d"], g0); is_("gpi", G["g", "g"], g0); is_("gmu", -G["g", "d"], g0)
            is_("cbb", C["g", "g"], c0); is_("cbe", -C["g", "s"], c0); is_("cbc", -C["g", "d"], c0); is_("ccc", C["d", "d"], c0)
        else:
            is_("id", i["d"], 3e-12); is_("vd", v[0] - v[2], 1e-6); is_("gd", G["d", "d"], g0); is_("cd", C["d", "d"], c0)

def deck(tmp, title, body, saves, analysis):
    """The same deck in both: ngspice's plot and treespice's"""
    log = ng(tmp, title, "", "\n".join([body, analysis]), ["save all " + " ".join(saves)] * bool(saves) + ["run", "write a.raw"])
    if not os.path.exists(f"{tmp}/a.raw"): sys.exit(f"{title}: ngspice failed\n{log[-2000:]}")
    open(f"{tmp}/a.cir", "w").write("\n".join([title, body, *([".save all " + " ".join(saves)] if saves else []), analysis, ".end", ""]))
    code, log = run([A.treespice, "--cpu", "-r", "b.raw", "a.cir"], tmp)
    if code: sys.exit(f"{title}: treespice failed\n{log[-2000:]}")
    return raw(f"{tmp}/a.raw")[0], raw(f"{tmp}/b.raw")[0]

def swept(tmp):
    """.dc point by point, .tran on a common time axis, .options savecurrents' vectors, and what is refused"""
    models = f".model n4 nmos {B4}\n.model p4 pmos {p(B4)}\n.model n1 nmos level=1 {LEVEL1}\n.model qn npn {Q}\n.model dd d is=1e-14 cjo=1p rs=5"
    dc = "vdd vdd 0 1.2\nvin in 0 0.6\nx1 in out vdd inv\n.subckt inv i o v\nm1 o i 0 0 n4 w=2u l=0.2u\nm2 o i v v p4 w=4u l=0.2u\n.ends\nvm vm 0 1.2\nm3 vm in e 0 n1 w=20u l=2u\nre e 0 10k\nvq vq 0 1.2\nq1 vq in f qn\nrf f 0 1k\nd1 in 0 dd"
    saves = [f"@{d}[{x}]" for d, l in (("m.x1.m1", "gm gds vth vdsat id"), ("m.x1.m2", "gm gds vth vdsat id"), ("m3", "gm gds id vgs"), ("q1", "gm ic ib cpi"), ("d1", "id gd cd"), ("re", "i p")) for x in l.split()]
    a, b = deck(tmp, "dc", models + "\n" + dc, saves, ".options reltol=1e-6\n.dc vin 0.05 1.15 0.1")
    for s in saves:
        ia, ib = a["vars"].index(s), b["vars"].index(s)
        big = max(abs(r[ia]) for r in a["rows"])
        for ra, rb in zip(a["rows"], b["rows"]): near(f"swept .dc {s} at vin = {ra[0]:.3g}", rb[ib], ra[ia], max(1e-11, 1e-6 * big), rel=3e-3)
        if len(a["rows"]) != len(b["rows"]): bad.append((f"swept .dc points", len(b["rows"]), len(a["rows"])))
    saves = ["@m.x1.m1[id]", "@m.x1.m1[gm]", "@m.x1.m1[vth]", "@m3[id]", "@m3[ig]", "@re[i]", "@cl[i]", "@q1[ic]", "@d1[id]"]
    a, b = deck(tmp, "tran", models + "\n" + dc.replace("vin in 0 0.6", "vin in 0 pulse(0 1.2 1n 1n 1n 4n 10n)") + "\ncl out 0 50f", saves, ".options reltol=1e-5\n.tran 20p 12n 0 10p")
    for s in saves:
        ia, ib = a["vars"].index(s), b["vars"].index(s)
        if s in ("@q1[ic]", "@m3[id]"):  # ngspice's leave out what the external base-collector, substrate and gate-drain capacitances carry: their sources' currents have it
            i = next(k for k, v in enumerate(a["vars"]) if v in {"q": ("i(vq)", "vq#branch"), "m": ("i(vm)", "vm#branch")}[s[1]])
            for row in a["rows"]: row[ia] = -row[i]
        swing = max(r[ia] for r in a["rows"]) - min(r[ia] for r in a["rows"])
        k = 0
        for t in [x * 1e-10 + .037e-9 for x in range(1, 119)]:  # off the corners
            def at(p, i):
                rows = p["rows"]; lo, hi = 0, len(rows) - 1
                while hi - lo > 1:
                    m = (lo + hi) // 2
                    if rows[m][0] <= t: lo = m
                    else: hi = m
                return rows[lo][i] + (t - rows[lo][0]) / (rows[hi][0] - rows[lo][0]) * (rows[hi][i] - rows[lo][i])
            near(f"swept .tran {s} at {t:.4g} s", at(b, ib), at(a, ia), 0.02 * swing, rel=0.02)
    body = models + "\n" + dc + "\nl1 out 0 1u\ni1 0 e 1u\ng1 0 e in 0 1u\nf1 0 e vdd 0.01\nb1 0 e i=1e-6*v(in)\ns1 e 0 in 0 sw\n.model sw sw vt=0.5 ron=1k"
    a, b = deck(tmp, "savecurrents", body, [], ".options savecurrents\n.op")
    A_, B_ = dict(zip(a["vars"], a["rows"][0])), dict(zip(b["vars"], b["rows"][0]))
    for v, y in A_.items():
        # ngspice's own: @q1[is] with the sign turned, a switch's at its other resistance, 0 for what BSIM4 has not (is, ig, ib)
        if v in ("@q1[is]", "@s1[i]") or (v.startswith("@m.x1") and "[id]" not in v): continue
        if v not in B_: bad.append((f"swept savecurrents: no {v}", math.nan, y))
        else: near(f"swept savecurrents {v}", B_[v], y, 2e-11 if v[0] == "@" else 1e-6)
    for d in ("m.x1.m1", "m.x1.m2", "m3"):  # a device's terminal currents sum to nothing
        near(f"swept savecurrents {d} sum", sum(B_[f"@{d}[{x}]"] for x in ("id", "is", "ig", "ib")), 0.0, 1e-10)
    near("swept savecurrents @s1[i]", B_["@s1[i]"], B_["v(e)"] / 1e3, 1e-12)
    for what, says in ((".save @m3[nonsense]", "mos1 has id is ig"), (".save @m9[id]", "no such device"), (".save @m1[id]", "m.x1.m1"), (".options savedevices=7", "savedevices"),
                       ("b2 0 e i=@m3[id]", "V() and I()"), (".options savedevices\n.step vin 0 1 0.5", ".step")):
        open(f"{tmp}/r.cir", "w").write("\n".join(["refused", models, dc, what, ".op", ".end", ""]))
        code, log = run([A.treespice, "--cpu", "r.cir"], tmp)
        global count
        count += 1
        if not code or says not in log: bad.append((f"swept refused: {what!r} says {log.strip().splitlines()[-1:]}", code, 1))
    # every value of every device: each model's own table too; ngspice loads the file
    open(f"{tmp}/r.cir", "w").write("\n".join(["all", models, dc, ".options savedevices=all", ".op", ".end", ""]))
    run([A.treespice, "--cpu", "-r", "all.raw", "r.cir"], tmp)
    plots = {q["name"]: q for q in raw(f"{tmp}/all.raw")}
    if set(plots) != {"Operating Point"} | {"Device Operating Points: " + x for x in ("mos", "bjt", "diode", "mos1 (own)", "bsim4va (own)", "bjt (own)", "diode (own)")}: bad.append((f"swept savedevices=all: {sorted(plots)}", 0, 1))
    if list(plots["Device Operating Points: mos"]["options"].values()) != ["m3", "m.x1.m1", "m.x1.m2"]: bad.append((f"swept devices {plots['Device Operating Points: mos']['options']}", 0, 1))
    open(f"{tmp}/l.cir", "w").write("load\n.control\nload all.raw\nsetplot\n.endc\n.end\n")
    log = run([A.ngspice, "-b", "l.cir"], tmp)[1]
    count += 1
    if "Device Operating Points: bsim4va (own)" not in log or "bad rawfile" in log: bad.append(("swept ngspice loads the file: " + log[-300:], 0, 1))

for name, f in [(c[0], lambda tmp, c=c: check(tmp, *c)) for c in CASES] + [("swept", swept)]:
    if A.k not in name: continue
    with tempfile.TemporaryDirectory() as tmp:
        os.symlink(os.path.join(ROOT, "datasets", "pdk"), f"{tmp}/pdk")
        n0, b0 = count, len(bad)
        f(tmp)
        print(f"{'PASS' if len(bad) == b0 else 'FAIL'}  {name:<12} {count - n0} values, {len(bad) - b0} outside {REL:g}; worst {worst[name][0]:.2g}: {worst[name][1]} = {worst[name][2]:.6g}, ngspice {worst[name][3]:.6g}" + (f"; ngspice's own is not its currents' slope {sloped[name]} times" if name in sloped else ""))
        if A.v:
            seen = {}
            for what, got, want in bad[b0:]: seen.setdefault((what.split("[")[-1].split("]")[0] if "@" in what else what.split()[2]), []).append((what, got, want))
            for n, l in seen.items():
                print(f"      {n}: {len(l)}")
                for what, got, want in l[:3]: print(f"         {what}: {got:.6g}, ngspice {want:.6g}")
sys.exit(bool(bad))
