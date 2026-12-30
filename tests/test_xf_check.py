#!/usr/bin/env python3
"""End-to-end check of `.xf` (SessionImpl::runXF + treespice CLI): the CLI's raw/CSV transfer functions match
  - the analytic RC low-pass H(f) = 1 / (1 + j 2 pi f R C), and
  - TreeSPICE's own forward `.ac` analysis for every V/I source of tests/xf/multi_source_rlc.cir (including a
    floating current source and a source inside a subcircuit), one source excited at a time.
Also checks the error path (unknown output node) exits non-zero.
    python3 tests/test_xf_check.py [--treespice build/treespice]"""
import argparse, csv, cmath, math, os, re, struct, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def run(cli, text, args=(), expect_ok=True):
    with tempfile.TemporaryDirectory() as d:
        net = os.path.join(d, "t.cir")
        open(net, "w").write(text)
        p = subprocess.run([cli, *args, net], capture_output=True, text=True)
        if expect_ok and p.returncode != 0:
            raise AssertionError(f"treespice failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
        return p, d

def read_csv(path):
    rows = list(csv.reader(open(path)))
    head, data = rows[0], rows[1:]
    cols = {}
    for j, name in enumerate(head):
        cols[name] = [float(r[j]) for r in data]
    return head, cols

def read_raw(path):
    """Parse a binary complex ngspice raw file -> (vars, rows of complex)."""
    b = open(path, "rb").read()
    i = b.index(b"Binary:\n")
    hdr = b[:i].decode().splitlines()
    nv = next(int(l.split(":")[1]) for l in hdr if l.startswith("No. Variables:"))
    npnt = next(int(l.split(":")[1]) for l in hdr if l.startswith("No. Points:"))
    assert any(l.strip() == "Flags: complex" for l in hdr)
    v0 = hdr.index("Variables:")
    names = [hdr[v0 + 1 + k].split()[1] for k in range(nv)]
    pos, rows = i + len(b"Binary:\n"), []
    for _ in range(npnt):
        row = []
        for _ in range(nv):
            re_, im = struct.unpack_from("<dd", b, pos)
            pos += 16
            row.append(complex(re_, im))
        rows.append(row)
    return names, rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--treespice", default=os.path.join(ROOT, "build", "treespice"))
    cli = os.path.abspath(ap.parse_args().treespice)

    # 1. RC low-pass vs analytic, from both CSV and raw
    rc = open(os.path.join(ROOT, "tests", "xf", "rc_lowpass.cir")).read()
    with tempfile.TemporaryDirectory() as d:
        csvp, rawp = os.path.join(d, "rc.csv"), os.path.join(d, "rc.raw")
        p, _ = run(cli, rc, ("--csv", csvp, "-r", rawp))
        assert ".xf: 1 source," in p.stdout, p.stdout
        head, cols = read_csv(csvp)
        assert head == ["frequency", "v(out)/v(v1)_re", "v(out)/v(v1)_im"], head
        f = cols["frequency"]
        assert len(f) == 61 and abs(f[0] - 1.0) < 1e-12 and abs(f[-1] - 1e6) < 1e-6, (f[0], f[-1])
        worst = 0.0
        for k, fk in enumerate(f):
            want = 1.0 / complex(1.0, 2 * math.pi * fk * 1e3 * 1e-6)
            got = complex(cols["v(out)/v(v1)_re"][k], cols["v(out)/v(v1)_im"][k])
            worst = max(worst, abs(got - want) / abs(want))
        assert worst < 1e-12, f"RC analytic error {worst}"
        rc_worst = worst
        names, rows = read_raw(rawp)
        assert names == ["frequency", "v(out)/v(v1)"], names
        assert len(rows) == len(f)
        for k, row in enumerate(rows):
            assert abs(row[0].real - f[k]) < 1e-12 * max(1.0, f[k])
            got = complex(cols["v(out)/v(v1)_re"][k], cols["v(out)/v(v1)_im"][k])
            assert abs(row[1] - got) <= 1e-15 * max(1.0, abs(got)), (k, row[1], got)

    # 2. Multi-source RLC: every source's .xf ratio equals forward .ac v(out,mid)/v(src) (or /i(src))
    rlc = open(os.path.join(ROOT, "tests", "xf", "multi_source_rlc.cir")).read()
    with tempfile.TemporaryDirectory() as d:
        csvp = os.path.join(d, "xf.csv")
        run(cli, rlc, ("--csv", csvp))
        head, cols = read_csv(csvp)
        xf_f = cols["frequency"]
        assert len(xf_f) == 41, len(xf_f)
        assert head == ["frequency", "v(out,mid)/v(v1)_re", "v(out,mid)/v(v1)_im",
                        "v(out,mid)/i(i1)_re", "v(out,mid)/i(i1)_im",
                        "v(out,mid)/i(i2)_re", "v(out,mid)/i(i2)_im",
                        "v(out,mid)/v(v.x1.vsub)_re", "v(out,mid)/v(v.x1.vsub)_im"], head
        # (column prefix, how to excite that source in the deck: find the line and append AC 1)
        excite = [("v(out,mid)/v(v1)", r"^(V1\b.*)$"),
                  ("v(out,mid)/i(i1)", r"^(I1\b.*)$"),
                  ("v(out,mid)/i(i2)", r"^(I2\b.*)$"),
                  ("v(out,mid)/v(v.x1.vsub)", r"^(\s*Vsub\b.*)$")]
        rlc_worst = 0.0
        for prefix, pat in excite:
            deck = re.sub(r"^\.xf[^\n]*$", ".ac dec 10 10 100k", rlc, flags=re.M | re.I)
            deck = re.sub(r"\s+AC\s+\S+", "", deck, flags=re.I)  # strip the original AC 1, excite only this source
            deck, n = re.subn(pat, r"\1 AC 1", deck, flags=re.M | re.I)
            assert n == 1, (pat, n)
            acp = os.path.join(d, "ac.csv")
            p, _ = run(cli, deck, ("--csv", acp))
            ahead, acols = read_csv(acp)
            assert ahead[0] == "frequency", ahead[:3]
            vout_re = "v(out)_re" if "v(out)_re" in acols else next(c for c in ahead if c.startswith("v(out)_re"))
            # v(out,mid) = v(out) - v(mid)
            vout_i = vout_re.replace("_re", "_im")
            vmid_re = next(c for c in ahead if c.startswith("v(mid)_re"))
            vmid_i = vmid_re.replace("_re", "_im")
            assert ahead[0] == "frequency" and len(acols["frequency"]) == len(xf_f)
            worst = 0.0
            for k, fk in enumerate(xf_f):
                assert abs(acols["frequency"][k] - fk) <= 1e-12 * max(1.0, fk), (fk, acols["frequency"][k])
                want = complex(acols[vout_re][k] - acols[vmid_re][k], acols[vout_i][k] - acols[vmid_i][k])
                got = complex(cols[prefix + "_re"][k], cols[prefix + "_im"][k])
                scale = max(1.0, abs(want), abs(got))
                worst = max(worst, abs(got - want) / scale)
            assert worst < 1e-10, f"{prefix}: adjoint vs forward AC error {worst}"
            rlc_worst = max(rlc_worst, worst)

    # 3. Error paths: unknown output node is a parse failure (non-zero exit)
    bad = rc.replace("v(out)", "v(nope)")
    p, _ = run(cli, bad, expect_ok=False)
    assert p.returncode != 0 and ".xf" in p.stderr, (p.returncode, p.stderr)

    print(f"test_xf_check: PASS (RC analytic {rc_worst:.1e}, 4 source ratios vs forward AC, worst {rlc_worst:.1e})")

if __name__ == "__main__":
    main()
