#!/usr/bin/env python3
"""The fast transient (.options fast) against the general path at a tight tolerance.
    python3 tests/fast_check.py --treespice build/treespice [-k name]
Every circuit is run on the CPU and, where there is one, on the GPU, and by both in turn. Edges must agree within 2 % of the time since the
input's own edge that caused them (or 1 ps), levels within 1 % of the supply away from edges, and the supply's charge within 2 % (or 1 fC)."""
import argparse, array, bisect, os, re, subprocess, sys, tempfile

V = 1.8
MOS = ".model n nmos level=1 vto=0.45 kp=220u lambda=0.06 cgso=0.3n cgdo=0.3n cj=1m cjsw=0.1n\n.model p pmos level=1 vto=-0.45 kp=90u lambda=0.08 cgso=0.3n cgdo=0.3n cj=1m cjsw=0.1n\n"
GEO = "l=0.18u ad=0.4p as=0.4p pd=2u ps=2u"


def inv(name, a, y, k=1.0, vdd="vdd"):
    return f"MP{name} {y} {a} {vdd} vdd p w={2 * k}u {GEO}\nMN{name} {y} {a} 0 0 n w={k}u {GEO}\n"


def pulse(name, td, tr, pw, per):
    return f"V{name} {name} 0 PULSE(0 {V} {td} {tr} {tr} {pw} {per})\n"


def chain(n):
    return pulse("in", "0.2n", "50p", "2n", "4n") + "".join(inv(i, f"c{i - 1}" if i else "in", f"c{i}") + f"C{i} c{i} 0 4f\n" for i in range(n))


def nand(name, a, b, y):
    return (f"MPA{name} {y} {a} vdd vdd p w=2u {GEO}\nMPB{name} {y} {b} vdd vdd p w=2u {GEO}\n"
            f"MNA{name} {y} {a} m{name} 0 n w=2u {GEO}\nMNB{name} m{name} {b} 0 0 n w=2u {GEO}\n")


def column(rows):
    """One column of 6-transistor memory: two bit lines join every cell, so the group has to be cut."""
    t = pulse("pre", "0.3n", "50p", "3n", "9n") + "MPL bl pre vdd vdd p w=4u " + GEO + "\nMPR br pre vdd vdd p w=4u " + GEO + "\nMPE bl pre br vdd p w=4u " + GEO + "\nCBL bl 0 20f\nCBR br 0 20f\n"
    for r in range(rows):
        t += (pulse("wl0", "0.6n", "50p", "1n", "9n") if r == 0 else f"Vwl{r} wl{r} 0 0\n")
        t += inv(f"a{r}", f"q{r}", f"b{r}") + inv(f"b{r}", f"b{r}", f"q{r}") + f"MXA{r} bl wl{r} q{r} 0 n w=0.8u {GEO}\nMXB{r} br wl{r} b{r} 0 n w=0.8u {GEO}\n"
    return t + ".ic " + " ".join(f"v(q{r})={0 if r % 3 == 0 else V} v(b{r})={V if r % 3 == 0 else 0}" for r in range(rows)) + "\n"


CASES = {
    "chain": (chain(12), "4n", ["c0", "c5", "c11"]),
    "ring": ("".join(inv(i, f"r{(i - 1) % 7}", f"r{i}") + f"C{i} r{i} 0 5f\n" for i in range(7)) + ".ic v(r0)=0 v(r1)=1.8 v(r2)=0 v(r3)=1.8 v(r4)=0 v(r5)=1.8 v(r6)=0.9\n", "2n", ["r0", "r3"]),
    "nand_tree": (pulse("a", "0.2n", "40p", "1n", "2n") + pulse("b", "0.7n", "40p", "1.5n", "3n") + nand("1", "a", "b", "x") + nand("2", "x", "b", "y") + nand("3", "x", "y", "z") + "C1 x 0 3f\nC2 y 0 3f\nC3 z 0 6f\n", "4n", ["x", "y", "z"]),
    "latch": (pulse("d", "0.3n", "40p", "1.1n", "2.3n") + pulse("g", "0.5n", "40p", "0.5n", "1n") + inv("g", "g", "gb") + f"MT1 m g d 0 n w=1u {GEO}\nMT2 m gb d vdd p w=2u {GEO}\n" + inv("1", "m", "q", 2)
              + inv("2", "q", "f", 0.5) + f"MT3 m gb f 0 n w=0.5u {GEO}\nMT4 m g f vdd p w=1u {GEO}\nCQ q 0 5f\n.ic v(m)=1.8 v(q)=0 v(f)=1.8\n", "5n", ["m", "q"]),
    # a stack whose inner node is pushed past the supply, where only its transistors' junctions hold it
    "pushed": (pulse("a", "0.2n", "40p", "1.1n", "2.3n") + pulse("b", "0.5n", "40p", "0.9n", "1.9n") + pulse("c", "0.8n", "40p", "0.7n", "1.6n")
               + "".join(f"MP{i} {d} {g} {s} vdd p w=2u {GEO}\nMN{i} {e} {g} {f} 0 n w=1u {GEO}\n" for i, (d, g, s, e, f) in enumerate((("p1", "a", "vdd", "n1", "0"), ("p2", "b", "p1", "n2", "n1"), ("y", "c", "p2", "y", "n2")))) + "CF c p2 3f\nCY y 0 2f\n" + inv("o", "y", "z") + "CZ z 0 3f\n", "5n", ["y", "z"]),
    "memory_column": (column(24), "3n", ["bl", "br", "q0", "q1"]),
    "wire": (pulse("in", "0.2n", "50p", "1.5n", "4n") + inv("d", "in", "w0", 4) + "".join(f"R{i} w{i} w{i + 1} 120\nC{i} w{i + 1} 0 3f\n" for i in range(8)) + inv("r", "w8", "y") + "Rs y z 0.001\nCY z 0 5f\nCC w4 y 1f\n", "4n", ["w4", "w8", "z"]),
    # a bias current mirrored into an inverter starved by it, a pulse of current into a capacitor, and a transconductor
    "currents": (pulse("in", "0.3n", "50p", "1.4n", "2.9n") + f"IB vdd b 60u\nMB1 b b 0 0 n w=2u {GEO}\nMB2 s b 0 0 n w=4u {GEO}\nMN y in s 0 n w=2u {GEO}\nMP y in vdd vdd p w=2u {GEO}\nCY y 0 6f\nCB b 0 10f\n"
                 + "IP 0 r PULSE(0 40u 0.5n 50p 50p 0.6n 3n)\nRP r 0 40k\nCP r 0 8f\nGT 0 t r 0 50u\nRT t 0 20k\nCT t 0 5f\n" + inv("t", "t", "u") + "CU u 0 3f\n", "5n", ["y", "r", "t", "u"]),
    "diode": (pulse("in", "0.2n", "50p", "1.5n", "4n") + inv("d", "in", "x", 4) + "RX x a 200\nD1 a vdd dd\nD2 0 a dd\nCA a 0 10f\nCK in a 20f\n.model dd d is=1e-16 n=1 cjo=5f vj=0.7 m=0.4 rs=20\n", "4n", ["x", "a"]),
}


def raw(path):
    b = open(path, "rb").read()
    i = b.find(b"Binary:\n")
    head = b[:i].decode()
    nv, n = int(re.search(r"No\. Variables:\s*(\d+)", head)[1]), int(re.search(r"No\. Points:\s*(\d+)", head)[1])
    names = [l.split()[1].lower() for l in head.split("Variables:\n")[1].splitlines() if l.startswith("\t")]
    a = array.array("d")
    a.frombytes(b[i + 8:i + 8 + 8 * nv * n])
    return {k: a[j::nv] for j, k in enumerate(names)}


def at(r, k, t):
    T, v = r["time"], r[k]
    i = min(max(bisect.bisect_left(T, t), 1), len(T) - 1)
    return v[i - 1] + (v[i] - v[i - 1]) * ((t - T[i - 1]) / (T[i] - T[i - 1]))


def edges(r, k):
    T, v, h = r["time"], r[k], V / 2
    return [T[i - 1] + (h - v[i - 1]) / (v[i] - v[i - 1]) * (T[i] - T[i - 1]) for i in range(1, len(T)) if (v[i - 1] - h) * (v[i] - h) < 0]


def charge(r):
    T, i = r["time"], r["i(vdd)"]
    return -sum((T[k] - T[k - 1]) * (i[k] + i[k - 1]) / 2 for k in range(1, len(T)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--treespice", required=True)
    ap.add_argument("-k", default="")
    a = ap.parse_args()
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        def run(name, body, options, tran, probes, env=None):
            deck = f"{tmp}/{name}.cir"
            open(deck, "w").write(f"* {name}\n{options}\n{MOS}VDD vdd 0 {V}\n{body}.save {' '.join(f'v({p})' for p in probes)} i(vdd)\n{tran}\n.end\n")
            p = subprocess.run([a.treespice, deck, "-r", deck + ".raw"], capture_output=True, text=True, env=dict(os.environ, **(env or {})))
            if p.returncode: raise RuntimeError(p.stderr + p.stdout)
            return raw(deck + ".raw"), p.stdout + p.stderr

        for name, (body, stop, probes) in CASES.items():
            if a.k not in name: continue
            ref, _ = run(name, body, ".options reltol=1e-5 bypass=0", f".tran 10p {stop} 0 1p", probes)
            seen = {}
            for where, env in (("cpu", {"TREESPICE_FAST_GPU": "1e18"}), ("gpu", {"TREESPICE_FAST_GPU": "0"}), ("gpu and cpu in turn", {"TREESPICE_FAST_GPU": "0", "TREESPICE_FAST_BUSY": "40", "TREESPICE_FAST_STATS": "1"})):
                r, said = run(name, body, ".options fast", f".tran 10p {stop}", probes, env)
                if "(fast:" not in said: print(f"FAIL {name}: the general solver ran: {said[-300:]}"); bad += 1; break
                if where != "cpu" and "gpu (" not in said: continue
                if "turn" in where:
                    if " and cpu" not in said: continue  # (a GPU with memory of its own)
                    turns = int(re.search(r"changed (\d+) times", said)[1])
                    where += f", {turns} changes"
                faults, worst, gap = [], 0.0, 0.0
                for p in probes:
                    k = f"v({p})"
                    x, y = edges(ref, k), edges(r, k)
                    if len(x) != len(y): faults.append(f"{k}: {len(y)} edges for {len(x)}"); continue
                    for s, t in zip(x, y):
                        worst = max(worst, abs(s - t))
                        if abs(s - t) > max(1e-12, 0.02 * (s if name == "ring" else 1e-10)): faults.append(f"{k}: edge at {s * 1e12:.1f} ps is {(t - s) * 1e12:+.2f} ps off")
                    for t in ref["time"]:
                        if abs(at(ref, k, t + 15e-12) - at(ref, k, t - 15e-12)) < 0.01 * V: gap = max(gap, min(abs(at(ref, k, t) - at(r, k, max(0.0, t + d))) for d in (0, -1e-12, 1e-12)))
                if gap > 0.01 * V: faults.append(f"a level is {gap * 1e3:.1f} mV off")
                took = charge(ref)
                q = charge(r) / took - 1
                if abs(q) > 0.02 and abs(q * took) > 1e-15: faults.append(f"the supply's charge is {100 * q:+.1f} % off")
                seen[where] = r
                print(f"{'FAIL' if faults else 'PASS'} {name} on the {where}: edges within {worst * 1e12:.2f} ps, levels {gap * 1e3:.1f} mV, charge {100 * q:+.2f} % of {took * 1e15:.1f} fC{'; ' + '; '.join(faults[:3]) if faults else ''}")
                bad += bool(faults)
        # what is stored leaks away however slowly, though nothing wakes its transistors: a microsecond, with a clock beside it that comes now and then
        if a.k in "leak":
            rs = ("1e8", "1e9", "4e9")
            body = pulse("g", "0.2n", "50p", "0.5n", "1") + pulse("k", "20n", "50p", "30n", "90n") + "".join(f"MT{i} s{i} g vdd 0 n w=1u {GEO}\nCS{i} s{i} 0 10f\nRS{i} s{i} 0 {r}\nCK{i} s{i} k 0.1f\n" + inv(f"o{i}", f"s{i}", f"o{i}") for i, r in enumerate(rs))
            names = [f"s{i}" for i in range(len(rs))]
            ref, _ = run("leak", body, ".options reltol=1e-5 bypass=0", ".tran 50p 1u 0 50p", names)
            for where, env in (("cpu", {"TREESPICE_FAST_GPU": "1e18"}), ("gpu", {"TREESPICE_FAST_GPU": "0"})):
                r, said = run("leak", body, ".options fast", ".tran 50p 1u", names, env)
                if where == "gpu" and "gpu (" not in said: continue
                off = max(abs(at(ref, f"v({n})", t * 1e-8) - at(r, f"v({n})", t * 1e-8)) for n in names for t in range(2, 100))
                lost = [at(ref, f"v({n})", 1e-9) - at(ref, f"v({n})", 0.99e-6) for n in names]
                print("PASS" if off < 0.01 * V else "FAIL", f"leak on the {where}: {', '.join(f'{x * 1e3:.0f}' for x in lost)} mV lost in a microsecond, within {off * 1e3:.1f} mV")
                bad += off >= 0.01 * V
        # and a circuit at rest is no work: one pair of edges (half an evaluation a step, over all of them), then a quiet forty times as long
        if a.k in "rest":
            _, said = run("rest", chain(12).replace("4n)", "1)") + "".join(inv(f"x{j}", "c11", f"o{j}") for j in range(50)), ".options fast", ".tran 50p 200n", ["c11"], {"TREESPICE_FAST_GPU": "1e18", "TREESPICE_FAST_STATS": "1"})
            each = float(re.search(r"([\d.e+-]+) evaluations a transistor a step", said)[1])
            print("PASS" if each < 0.8 else "FAIL", f"at rest: {each:.2g} evaluations a transistor a step")
            bad += each >= 0.8
        # a path of thousands of gates starts settled to its end, not where the settling had got to
        if a.k in "deep":
            n = 4000
            for where, env in (("cpu", {"TREESPICE_FAST_GPU": "1e18"}), ("gpu", {"TREESPICE_FAST_GPU": "0"})):
                r, said = run("deep", chain(n), ".options fast", ".tran 10p 1n", ["c7", f"c{n - 2}", f"c{n - 1}"], env)
                if where == "gpu" and "gpu (" not in said: continue
                ok = "still moves" not in said and abs(r[f"v(c{n - 2})"][0] - V) < 1e-3 > abs(r[f"v(c{n - 1})"][0]) and len(edges(r, "v(c7)")) == 1 and not edges(r, f"v(c{n - 1})")
                print("PASS" if ok else "FAIL", f"{n} gates in a row on the {where} start settled")
                bad += not ok
        # the same answer whatever the number of threads
        one, many = (run("threads", "".join(chain(8).replace("c", f"k{j}_").replace("in", "in") if j else chain(8) for j in range(1)) + "".join(inv(f"x{j}", "c7", f"o{j}") for j in range(1200)), ".options fast", ".tran 10p 2n", ["c7", "o0"],
                         {"TREESPICE_THREADS": t, "TREESPICE_FAST_GPU": "1e18"})[0] for t in ("1", "6"))
        same = one == many
        print("PASS" if same else "FAIL", "1 and 6 threads give the same bits")
        bad += not same
        # a circuit it cannot take goes to the general solver, and says so
        _, said = run("inductor", "VI in 0 PULSE(0 1 0 10p 10p 1n 2n)\nL1 in a 1n\nR1 a 0 50\n", ".options fast", ".tran 10p 1n", ["a"])
        ok = "inductors; the general solver ran" in said and "(fast:" not in said
        print("PASS" if ok else "FAIL", "an inductor goes to the general solver, with the reason")
        bad += not ok
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
