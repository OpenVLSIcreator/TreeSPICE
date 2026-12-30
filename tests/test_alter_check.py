#!/usr/bin/env python3
"""Runnable check for the minimal .alter deck splitter.

Deck with .param and element overlay cards: the base deck runs unchanged and each .alter block
is applied cumulatively before expansion. Checks:
  1. divider values (base, .param R1, .param R2, element R2 override) in CSV against the analytic
     Vout = V * R2 / (R1 + R2), and that the raw file holds one plot per run;
  2. .alter changing C1 in an AC deck against the analytic RC low-pass for every frequency.
"""
import argparse
import csv
import math
import os
import subprocess
import sys
import tempfile


def run(ts, args):
    r = subprocess.run([ts] + args, capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"treespice failed ({r.returncode}): {r.stderr}\n{r.stdout}")
    return r


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise AssertionError(f"{path}: expected 1 row, got {len(rows)}")
    return {k: float(v) for k, v in rows[0].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--treespice", default="build/treespice")
    a = ap.parse_args()
    ts = os.path.abspath(a.treespice)
    with tempfile.TemporaryDirectory() as tmp:
        div = os.path.join(tmp, "alter_div.cir")
        open(div, "w").write(
            "Alter divider\n"
            "V1 in 0 1\n"
            "R1 in out {R1}\n"
            "R2 out 0 {R2}\n"
            ".param R1=1k R2=1k\n"
            ".op\n"
            ".alter\n"
            ".param R1=2k\n"
            ".alter\n"
            ".param R2=3k\n"
            ".alter\n"
            "R2 out 0 4k\n"
            ".end\n"
        )
        out_csv = os.path.join(tmp, "div.csv")
        raw = os.path.join(tmp, "div.raw")
        run(ts, ["--csv", out_csv, "-r", raw, "--ascii", div])
        # base, R1=2k, R1=2k+R2=3k, then element R2=4k on top of R1=2k
        expected = [(1e3, 1e3), (2e3, 1e3), (2e3, 3e3), (2e3, 4e3)]
        paths = [out_csv] + [os.path.join(tmp, f"div_alter{k}.csv") for k in range(1, 4)]
        for k, (path, (r1, r2)) in enumerate(zip(paths, expected)):
            if not os.path.exists(path):
                raise AssertionError(f"missing {path}")
            v = read_csv(path)["v(out)"]
            want = r2 / (r1 + r2)
            if abs(v - want) > 1e-12:
                raise AssertionError(f"alter run {k}: v(out)={v} want {want}")
        raw_text = open(raw).read()
        plots = raw_text.count("Plotname: Operating Point")
        if plots != 4:
            raise AssertionError(f"expected 4 operating-point plots in raw, got {plots}")
        print(f"PASS .alter divider: {len(expected)} runs, {plots} raw plots")

        ac = os.path.join(tmp, "alter_rc.cir")
        open(ac, "w").write(
            "Alter RC\n"
            "V1 in 0 AC 1\n"
            "R1 in out 1k\n"
            "C1 out 0 1u\n"
            ".ac dec 1 1 100\n"
            ".alter\n"
            "C1 out 0 2u\n"
            ".end\n"
        )
        ac_csv = os.path.join(tmp, "rc.csv")
        run(ts, ["--csv", ac_csv, ac])
        for k, c in enumerate([1e-6, 2e-6]):
            path = ac_csv if k == 0 else os.path.join(tmp, "rc_alter1.csv")
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != 3:
                raise AssertionError(f"{path}: expected 3 AC points, got {len(rows)}")
            for row in rows:
                freq = float(row["frequency"])
                mag = math.hypot(float(row["v(out)_re"]), float(row["v(out)_im"]))
                want = 1.0 / math.sqrt(1.0 + (2.0 * math.pi * freq * 1e3 * c) ** 2)
                if abs(mag - want) > 1e-12 * max(1.0, want):
                    raise AssertionError(f"C={c} f={freq}: |H|={mag} want {want}")
        print("PASS .alter AC: C=1u and C=2u match analytic RC low-pass on all 3 points")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print("FAIL", e)
        sys.exit(1)
