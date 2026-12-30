#!/usr/bin/env python3
"""Tests for CSV/VCD export, output/postproc/CLI fixes, and convergence diagnostics.

    python3 tests/test_formats_and_diag.py [--build build]
"""
import argparse, csv, io, math, os, re, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLOAT_RE = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")
SIMPLE_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")
VCD_ID_RE = re.compile(r"^[!-~]+$")


def parse_and_validate_vcd(text):
    """Strict IEEE 1364 VCD parser/validator for analog real 64 and 1-bit wire dumps.
    Returns (timescale, vars_by_id, changes_by_id)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    assert lines, "empty VCD"
    has_timescale = False
    has_enddefs = False
    has_dumpvars = False
    has_t0 = False
    in_header = True
    in_dumpvars = False
    in_skip = False
    scope_depth = 0
    timescale = None
    vars_by_id = {}
    changes = {}
    prev_tick = None
    cur_tick = None

    i = 0
    while i < len(lines):
        ln = lines[i]
        i += 1
        if in_skip:
            if ln == "$end":
                in_skip = False
            continue
        if in_header:
            if ln.startswith("$date") or ln.startswith("$version") or ln.startswith("$comment"):
                if not ln.endswith("$end"):
                    in_skip = True
            elif ln.startswith("$timescale"):
                if not ln.endswith("$end"):
                    # multi-line timescale
                    parts = [ln]
                    while i < len(lines) and not parts[-1].endswith("$end"):
                        parts.append(lines[i])
                        i += 1
                    ln = " ".join(parts)
                m = re.match(r"^\$timescale\s+(\d+)\s*([munpf]?s)\s+\$end$", ln)
                assert m, f"invalid $timescale: {ln!r}"
                timescale = f"{m.group(1)}{m.group(2)}"
                has_timescale = True
            elif ln.startswith("$scope"):
                m = re.match(r"^\$scope\s+\w+\s+(\S+)\s+\$end$", ln)
                assert m and SIMPLE_ID_RE.match(m.group(1)), f"invalid $scope: {ln!r}"
                scope_depth += 1
            elif ln == "$upscope $end":
                scope_depth -= 1
                assert scope_depth >= 0, "unmatched $upscope"
            elif ln.startswith("$var"):
                m = re.match(r"^\$var\s+(real|wire)\s+(\d+)\s+(\S+)\s+(\S+)\s+\$end$", ln)
                assert m, f"invalid $var: {ln!r}"
                vtype, width, vid, vname = m.group(1), int(m.group(2)), m.group(3), m.group(4)
                assert VCD_ID_RE.match(vid), f"invalid VCD id: {vid!r}"
                assert SIMPLE_ID_RE.match(vname), f"invalid VCD ref name: {vname!r}"
                assert vid not in vars_by_id, f"duplicate VCD id: {vid!r}"
                if vtype == "wire":
                    assert width == 1, f"expected wire width 1, got {width}"
                else:
                    assert width in (1, 64), f"unexpected real width {width}"
                vars_by_id[vid] = (vtype, width, vname)
                changes[vid] = []
            elif ln == "$enddefinitions $end":
                assert scope_depth == 0, f"unclosed $scope at $enddefinitions (depth={scope_depth})"
                has_enddefs = True
                in_header = False
            else:
                raise AssertionError(f"unexpected header line: {ln!r}")
        else:
            if ln == "$dumpvars":
                assert not in_dumpvars, "nested $dumpvars"
                in_dumpvars = True
                has_dumpvars = True
                continue
            if ln == "$end":
                assert in_dumpvars, "unexpected $end"
                in_dumpvars = False
                continue
            if ln.startswith("#"):
                assert not in_dumpvars, "timestamp inside $dumpvars"
                tok = ln[1:]
                assert tok.isdigit(), f"invalid timestamp: {ln!r}"
                tick = int(tok)
                if prev_tick is not None:
                    assert tick >= prev_tick, f"non-monotonic timestamp {tick} < {prev_tick}"
                prev_tick = tick
                cur_tick = tick
                if tick == 0:
                    has_t0 = True
                continue
            assert cur_tick is not None, f"value change before any timestamp: {ln!r}"
            if ln[0] in "rR":
                parts = ln.split()
                assert len(parts) == 2, f"invalid real value line: {ln!r}"
                num_str, vid = parts[0][1:], parts[1]
                assert vid in vars_by_id and vars_by_id[vid][0] == "real", f"real change for non-real id: {ln!r}"
                assert FLOAT_RE.match(num_str), f"invalid real literal: {ln!r}"
                val = float(num_str)
                assert math.isfinite(val), f"non-finite VCD real: {ln!r}"
                changes[vid].append((cur_tick, val))
            elif ln[0] in "01xXzZ":
                bit, vid = ln[0].lower(), ln[1:]
                assert vid in vars_by_id and vars_by_id[vid][0] == "wire", f"bit change for non-wire id: {ln!r}"
                changes[vid].append((cur_tick, bit))
            else:
                raise AssertionError(f"invalid value change line: {ln!r}")

    assert has_timescale, "missing $timescale"
    assert has_enddefs, "missing $enddefinitions"
    assert has_dumpvars, "missing $dumpvars"
    assert has_t0, "missing #0"
    assert not in_dumpvars, "unclosed $dumpvars"
    assert vars_by_id, "no $var declarations"
    return timescale, vars_by_id, changes


def read_raw_ascii(path):
    lines = open(path).read().splitlines()
    vars_ = []
    idx = 0
    while lines[idx] != "Variables:":
        idx += 1
    idx += 1
    while lines[idx] not in ("Values:", "Binary:"):
        f = lines[idx].split()
        vars_.append(f[1])
        idx += 1
    idx += 1
    nv = len(vars_)
    vals = []
    for ln in lines[idx:]:
        f = ln.split()
        if not f:
            continue
        tok = f[-1] if len(vals) % nv else f[1]
        vals.append(float(tok))
    rows = [vals[k * nv:(k + 1) * nv] for k in range(len(vals) // nv)]
    return vars_, rows


def close(a, b, rtol=1e-9, atol=1e-12):
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=os.path.join(ROOT, "build"))
    args = ap.parse_args()
    build = os.path.abspath(args.build)
    ts = os.path.join(build, "treespice")
    dump = os.path.join(build, "acutesim_engine_dump")
    lib = os.path.join(build, "libacutesim_engine.a")
    for p in (ts, dump, lib):
        assert os.path.exists(p), f"missing build artifact: {p}"

    with tempfile.TemporaryDirectory(prefix="ts_fmt_") as tmp:
        # 1. CSV + VCD round-trip on .tran (with analog + thresholded digital)
        tran_cir = os.path.join(tmp, "tran.cir")
        open(tran_cir, "w").write(
            "RC pulse\n"
            "V1 in 0 PULSE(0 2 0 1n 1n 5n 20n)\n"
            "R1 in out 1k\n"
            "C1 out 0 1p\n"
            ".tran 0.5n 20n\n"
            ".end\n"
        )
        raw_p = os.path.join(tmp, "tran.raw")
        csv_p = os.path.join(tmp, "tran.csv")
        vcd_p = os.path.join(tmp, "tran.vcd")
        r = subprocess.run([ts, "-r", raw_p, "--ascii", "--csv", csv_p, "--vcd", vcd_p, "--vcd-threshold", "1.0", tran_cir],
                           capture_output=True, text=True)
        assert r.returncode == 0, f"tran failed: {r.stderr}"
        rvars, rrows = read_raw_ascii(raw_p)
        with open(csv_p, newline="") as f:
            rows = list(csv.reader(f))
        assert rows[0] == rvars, f"CSV header {rows[0]} != raw {rvars}"
        assert len(rows) - 1 == len(rrows), f"CSV row count {len(rows)-1} != raw {len(rrows)}"
        for crow, rrow in zip(rows[1:], rrows):
            assert all(close(float(c), rv) for c, rv in zip(crow, rrow)), f"CSV mismatch: {crow} vs {rrow}"
        vcd_txt = open(vcd_p).read()
        timescale, vvars, vchg = parse_and_validate_vcd(vcd_txt)
        real_names = {v[2] for v in vvars.values() if v[0] == "real"}
        wire_names = {v[2] for v in vvars.values() if v[0] == "wire"}
        assert "v_out" in real_names and "i_v1" in real_names, f"missing real vars: {real_names}"
        assert "v_out" in wire_names and "i_v1" not in wire_names, f"bad wire vars: {wire_names}"
        vout_wire_id = next(vid for vid, v in vvars.items() if v[0] == "wire" and v[2] == "v_out")
        bits = {b for _, b in vchg[vout_wire_id]}
        assert {"0", "1"}.issubset(bits), f"expected 0 and 1 transitions on v_out, got {bits}"
        print(f"PASS tran CSV round-trip ({len(rrows)} pts) + VCD ({timescale}, {len(vvars)} vars, bits={sorted(bits)})")

        # 2. CSV quoting on comma expression + complex .ac split + greedy wrap fix + VCD rejects complex .ac
        ac_cir = os.path.join(tmp, "ac.cir")
        open(ac_cir, "w").write(
            "AC wrap test\n"
            "V1 a 0 DC 0 AC 1\n"
            "R1 a out 1k\n"
            "C1 out 0 1u\n"
            ".ac dec 2 100 10k\n"
            ".print ac v(out) mag(v(out)) mag(v(a)) mag(v(out)+v(a)) real(v(out)) imag(v(out)) v(a,out)\n"
            ".save v(out) v(a,out)\n"
            ".end\n"
        )
        ac_csv = os.path.join(tmp, "ac.csv")
        ac_vcd = os.path.join(tmp, "ac.vcd")
        r = subprocess.run([ts, "--csv", ac_csv, ac_cir], capture_output=True, text=True)
        assert r.returncode == 0, f"ac failed: {r.stderr}"
        with open(ac_csv, newline="") as f:
            ac_rows = list(csv.DictReader(f))
        assert ac_rows and "v(out)_re" in ac_rows[0] and "v(out)_im" in ac_rows[0]
        assert "v(a,out)_re" in ac_rows[0] and "v(a,out)_im" in ac_rows[0]
        # Verify nested mag(v(out)+v(a)) matches hypot(real(v(out))+1, imag(v(out)))
        data_lines = [ln for ln in r.stdout.splitlines() if ln and ln[0].isdigit() and "\t" in ln]
        assert len(data_lines) == len(ac_rows), f"table rows {len(data_lines)} vs csv {len(ac_rows)}"
        for ln in data_lines:
            toks = [float(x) for x in ln.replace(",", " ").split()]
            # Index, freq, v(out)_re, v(out)_im, mag(v(out)), mag(v(a)), mag(v(out)+v(a)), real(v(out)), imag(v(out)), v(a,out)_re, v(a,out)_im
            expect_sum_mag = math.hypot(toks[7] + 1.0, toks[8])
            assert close(toks[6], expect_sum_mag, rtol=1e-5, atol=1e-6), f"nested wrap bug: {toks}"
        # Verify mag(v(out))+mag(v(a)) is NOT greedily unwrapped as mag("v(out))+mag(v(a")
        greedy_cir = os.path.join(tmp, "ac_greedy.cir")
        open(greedy_cir, "w").write(
            "AC greedy\nV1 a 0 DC 0 AC 1\nR1 a out 1k\nC1 out 0 1u\n"
            ".ac dec 2 100 10k\n.print ac mag(v(out))+mag(v(a))\n.end\n"
        )
        rg = subprocess.run([ts, greedy_cir], capture_output=True, text=True)
        assert rg.returncode == 1 and "function MAG() is not supported yet" in rg.stderr, f"unexpected greedy error: {rg.stderr}"
        r_vcd = subprocess.run([ts, "--vcd", ac_vcd, ac_cir], capture_output=True, text=True)
        assert r_vcd.returncode != 0 and "complex" in r_vcd.stderr.lower(), f"expected VCD refusal on .ac: {r_vcd.returncode} {r_vcd.stderr}"
        print("PASS ac CSV complex/quoting + greedy wrap fix + VCD rejects .ac")

        # 3. .op alongside .dc runs BOTH (no longer silently dropped), and --op on a .dc netlist runs .op
        opdc_cir = os.path.join(tmp, "opdc.cir")
        open(opdc_cir, "w").write(
            "OP and DC\n"
            "V1 in 0 2\n"
            "R1 in out 1k\n"
            "R2 out 0 1k\n"
            ".op\n"
            ".dc V1 0 4 2\n"
            ".print dc v(out)\n"
            ".end\n"
        )
        opdc_csv = os.path.join(tmp, "opdc.csv")
        r = subprocess.run([ts, "--csv", opdc_csv, opdc_cir], capture_output=True, text=True)
        assert r.returncode == 0, f"opdc failed: {r.stderr}"
        assert "Node                                  Voltage" in r.stdout, "missing .op output alongside .dc"
        assert "DC transfer characteristic" in r.stdout, "missing .dc output"
        assert os.path.exists(os.path.join(tmp, "opdc_op.csv")) and os.path.exists(os.path.join(tmp, "opdc_dc.csv"))
        r_op = subprocess.run([ts, "--op", opdc_cir], capture_output=True, text=True)
        assert r_op.returncode == 0 and "Node                                  Voltage" in r_op.stdout and ".dc analysis" not in r_op.stdout
        print("PASS .op alongside .dc + --op override")

        # 4. .if 0 and lines after .end ignored by analysisCards() and hasKeepCard() (streaming still active!)
        if_cir = os.path.join(tmp, "if_stream.cir")
        open(if_cir, "w").write(
            "IF and END filter\n"
            "V1 in 0 PULSE(0 1 0 1n 1n 5n 10n)\n"
            "R1 in out 1k\n"
            "C1 out 0 1n\n"
            ".if 0\n"
            ".save v(out)\n"
            ".dc V1 0 1 0.5\n"
            ".endif\n"
            ".tran 1n 5n\n"
            ".end\n"
            ".save v(out)\n"
            ".dc V1 0 2 1\n"
        )
        if_raw = os.path.join(tmp, "if_stream.raw")
        r = subprocess.run([ts, "-r", if_raw, "--diag", if_cir], capture_output=True, text=True)
        assert r.returncode == 0, f"if_stream failed: {r.stderr}"
        assert "points streamed to" in r.stdout, f"expected streaming (keeps inside .if 0 / after .end should be ignored): {r.stdout}"
        assert ".dc analysis" not in r.stdout, f".dc inside .if 0 / after .end ran: {r.stdout}"
        assert "[diag] analysis=tran converged=1" in r.stdout, f"missing --diag on stdout: {r.stdout}"
        print("PASS .if 0 / after .end filtering + streaming + --diag on success")

        # 5. Non-converging / failing netlist: acutesim_engine_dump exit 1 + stderr [diag] + intact stdout; treespice stderr [diag]
        bad_cir = os.path.join(tmp, "bad.cir")
        open(bad_cir, "w").write(
            "Floating node singular\n"
            "V1 a 0 1\n"
            "C1 a b 1n\n"
            "C2 b 0 1n\n"
            ".op\n"
            ".end\n"
        )
        # Note: engine may add gmin to floating node; use an intentional voltage-source loop for guaranteed failure
        open(bad_cir, "w").write(
            "Voltage source loop\n"
            "V1 a 0 1\n"
            "V2 a 0 2\n"
            ".op\n"
            ".end\n"
        )
        rd = subprocess.run([dump, bad_cir, "cpu", "dc"], capture_output=True, text=True)
        assert rd.returncode == 1, f"expected engine_dump exit 1 on !converged, got {rd.returncode}"
        assert rd.stdout.startswith("CONVERGED 0\nERROR "), f"engine_dump stdout protocol broken: {rd.stdout!r}"
        assert "[diag] analysis=dc converged=0" in rd.stderr, f"missing stderr diag on engine_dump: {rd.stderr!r}"
        assert "Stopped after " in rd.stderr or "provenance=" not in rd.stderr, f"misleading 'Converged in' prefix: {rd.stderr!r}"
        rt = subprocess.run([ts, bad_cir], capture_output=True, text=True)
        assert rt.returncode == 1 and "[diag] analysis=op converged=0" in rt.stderr
        # Also verify --diag on converged engine_dump run keeps stdout untouched
        ok_cir = os.path.join(tmp, "ok.cir")
        open(ok_cir, "w").write("OK\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n")
        rd_ok = subprocess.run([dump, "--diag", ok_cir, "cpu", "dc"], capture_output=True, text=True)
        assert rd_ok.returncode == 0 and rd_ok.stdout.startswith("CONVERGED 1\n")
        assert "[diag] analysis=dc converged=1" in rd_ok.stderr
        print("PASS engine_dump exit code + stderr [diag] + stdout protocol preserved")

        # 6. .step CSV with outer column + .noise multi-table CSV
        step_cir = os.path.join(tmp, "step.cir")
        open(step_cir, "w").write(
            "Step test\n"
            ".param rx=1k\n"
            "V1 in 0 2\n"
            "R1 in out 1k\n"
            "R2 out 0 {rx}\n"
            ".step param rx list 1k 3k\n"
            ".op\n"
            ".end\n"
        )
        step_csv = os.path.join(tmp, "step.csv")
        r = subprocess.run([ts, "--csv", step_csv, step_cir], capture_output=True, text=True)
        assert r.returncode == 0, f"step failed: {r.stderr}"
        with open(step_csv, newline="") as f:
            srows = list(csv.DictReader(f))
        assert len(srows) == 2 and any("rx" in k.lower() for k in srows[0].keys()), f"bad step CSV: {srows}"
        print("PASS .step CSV outer column")

        noise_cir = os.path.join(tmp, "noise.cir")
        open(noise_cir, "w").write(
            "Noise test\n"
            "V1 1 0 DC 1 AC 1\n"
            "R1 1 2 1k\n"
            "R2 2 0 1k\n"
            "C1 2 0 1n\n"
            ".noise v(2) V1 dec 2 1 100\n"
            ".end\n"
        )
        noise_csv = os.path.join(tmp, "noise.csv")
        r = subprocess.run([ts, "--csv", noise_csv, noise_cir], capture_output=True, text=True)
        assert r.returncode == 0, f"noise failed: {r.stderr}"
        assert os.path.exists(noise_csv) and os.path.exists(os.path.join(tmp, "noise_integrated_noise.csv"))
        print("PASS .noise multi-table CSV")

        # 7. .stb margin wrap test (3-pole amp with gain/phase crossover + negative DC gain loop)
        stb_cir = os.path.join(tmp, "stb.cir")
        open(stb_cir, "w").write(
            "STB 3-pole\n"
            "VPRB x y dc 0\n"
            "E1 o1 0 0 x 100\n"
            "R1 o1 n1 1k\n"
            "C1 n1 0 159.155n\n"
            "E2 o2 0 n1 0 1\n"
            "R2 o2 n2 1k\n"
            "C2 n2 0 159.155n\n"
            "E3 o3 0 n2 0 1\n"
            "R3 o3 n3 1k\n"
            "C3 n3 0 159.155n\n"
            "E4 o 0 n3 0 1\n"
            "RO o y 1\n"
            ".stb dec 20 100 100k VPRB\n"
            ".end\n"
        )
        r_stb = subprocess.run([ts, stb_cir], capture_output=True, text=True)
        assert r_stb.returncode == 0, f"stb failed: {r_stb.stderr}"
        # Analytic: T(s) = 100 / (1 + s/w0)^3, f0 = 1 kHz; phase = -180 at sqrt(3)*f0 = 1732 Hz, |T|=100/8=12.5 => GM=-21.94 dB
        mg = re.search(r"Gain margin = ([-+]?\d+\.?\d*) dB at ([-+]?\d+\.?\d*) Hz", r_stb.stdout)
        mp = re.search(r"Phase margin = ([-+]?\d+\.?\d*) deg at ([-+]?\d+\.?\d*) Hz", r_stb.stdout)
        assert mg and mp, f"missing stb margins: {r_stb.stdout}"
        assert abs(float(mg.group(1)) - (-21.938)) < 0.2, f"bad GM: {mg.group(0)}"
        assert abs(float(mg.group(2)) - 1732.0) < 30.0, f"bad f180: {mg.group(0)}"
        assert float(mp.group(1)) < 0.0, f"expected negative PM for unstable 3-pole loop: {mp.group(0)}"
        print(f"PASS .stb 3-pole margins: {mp.group(0)}; {mg.group(0)}")

        # 8. C++ unit tests for PostProcEngine, output.cpp (0-row, deterministic date, localtime_r threads,
        #    VCD >94 IDs, -0.0, NaN threshold -> x, XSPICE 12-state mapping), and formatDiagnostics.
        cxx = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
        assert cxx, "no C++ compiler found"
        unit_cpp = os.path.join(tmp, "unit.cpp")
        unit_bin = os.path.join(tmp, "unit")
        open(unit_cpp, "w").write(r'''
#include "engine_api/output.h"
#include "infrastructure/postproc_engine.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

using namespace acutesim;
using namespace acutesim::compute::postproc;
using compute::orchestration::SimulationResponseDTO;

int main() {
    constexpr double kPi = 3.14159265358979323846;

    // PostProcEngine: fail-closed + phase() + complex arithmetic
    PostProcEngine pp;
    Waveform rw;
    rw.name = "v(a)";
    rw.time = {0.0, 1.0, 2.0};
    rw.values = {2.0, -3.0, std::numeric_limits<double>::quiet_NaN()};
    Waveform cw;
    cw.name = "v(z)";
    cw.isComplex = true;
    cw.time = {1.0, 2.0, 3.0, 4.0, 5.0};
    cw.complexValues = {{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}};
    Waveform ew;
    ew.name = "v(empty)";
    pp.setWaveforms({{"v(a)", rw}, {"v(z)", cw}, {"v(empty)", ew}});

    auto chkFail = [&](const std::string& expr) {
        auto op = pp.evaluate(expr);
        assert(!op.valid && std::isnan(op.scalarVal));
        assert(!op.error.empty());
    };
    for (const char* bad : {"", "   ", "@", "1 + @", "1 + 2 foo", "1.5abc", "(1+2", "\"unterm",
                            "v()", "v(missing)", "unknown_var", "unknown_fn(1)", "mag()",
                            "average(3)", "average(v(empty))", "1 + unknown_var", "mag(unknown_var)",
                            "2 * )", "1e500", "v(a"}) {
        chkFail(bad);
    }

    auto p1 = pp.evaluate("phase(1)");
    assert(p1.valid && std::abs(p1.scalarVal - 0.0) < 1e-12);
    auto pm1 = pp.evaluate("phase(-1)");
    assert(pm1.valid && std::abs(pm1.scalarVal - kPi) < 1e-12);
    auto pr = pp.evaluate("phase(v(a))");
    assert(pr.valid && pr.type == OperandType::Waveform && pr.wave.unit == "rad");
    assert(pr.wave.values[0] == 0.0 && std::abs(pr.wave.values[1] - kPi) < 1e-12 && std::isnan(pr.wave.values[2]));
    auto pc = pp.evaluate("phase(v(z))");
    assert(pc.valid && pc.type == OperandType::Waveform && pc.wave.unit == "rad");
    assert(std::abs(pc.wave.values[0] - 0.0) < 1e-12);
    assert(std::abs(pc.wave.values[1] - kPi / 2.0) < 1e-12);
    assert(std::abs(pc.wave.values[2] - kPi) < 1e-12);
    assert(std::abs(pc.wave.values[3] + kPi / 2.0) < 1e-12);
    assert(std::abs(pc.wave.values[4] - kPi / 4.0) < 1e-12);
    auto mc = pp.evaluate("mag(v(z))");
    assert(mc.valid && std::abs(mc.wave.values[4] - std::sqrt(2.0)) < 1e-12);
    auto csum = pp.evaluate("v(z) * 2");
    assert(csum.valid && csum.wave.isComplex && std::abs(csum.wave.complexValues[1].imag() - 2.0) < 1e-12);
    auto avgc = pp.evaluate("average(v(z))");
    assert(avgc.valid && avgc.type == OperandType::ComplexScalar && std::abs(avgc.complexVal.real() - 0.2) < 1e-12);
    auto dbz = pp.evaluate("dB20(v(z))");
    assert(dbz.valid && dbz.wave.unit == "dB" && std::abs(dbz.wave.values[4] - 20.0 * std::log10(std::sqrt(2.0) + 1e-12)) < 1e-9);

    // writeRawHeader: deterministic date, empty date, and concurrent localtime_r safety
    OutputTable emptyScaled;
    emptyScaled.plotName = "Transient Analysis";
    emptyScaled.scaleName = "time";
    emptyScaled.columns = {{"v(out)", "voltage", {}, false}};
    std::ostringstream osDet, osEmpty, osCsv, osRaw;
    writeRawHeader(osDet, emptyScaled, 0, "T", true, std::string("Thu Jan 01 00:00:00  1970"));
    assert(osDet.str().find("Date: Thu Jan 01 00:00:00  1970\n") != std::string::npos);
    assert(osDet.str().find("No. Points: 0\n") != std::string::npos);
    writeRawHeader(osEmpty, emptyScaled, 0, "T", true, std::string(""));
    assert(osEmpty.str().find("Date: \n") != std::string::npos);
    writeCsv(osCsv, emptyScaled);
    assert(osCsv.str() == "time,v(out)\n");
    writeRaw(osRaw, emptyScaled, "T", true, std::string(""));
    assert(osRaw.str().find("No. Points: 0\n") != std::string::npos);
    // writeDeviceTables forwards the optional date to its raw headers (deterministic savedevices plots)
    SimulationResponseDTO devResp;
    devResp.deviceTables.push_back({"nmos", false, {"id", "gm"}, {"m1"}, {1e-3, 2e-3}});
    std::ostringstream osDev;
    writeDeviceTables(osDev, devResp, "T", true, std::string("Thu Jan 01 00:00:00  1970"));
    assert(osDev.str().find("Date: Thu Jan 01 00:00:00  1970\n") != std::string::npos);
    assert(osDev.str().find("Option: device0 = m1\n") != std::string::npos);
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&]() {
            for (int k = 0; k < 50; ++k) {
                std::ostringstream s;
                writeRawHeader(s, emptyScaled, 0, "T", true);
                assert(s.str().find("Date: ") != std::string::npos);
            }
        });
    }
    for (auto& th : threads) th.join();

    // writeVcd: >94 signals (2-char IDs), -0.0 normalization, NaN threshold -> x, XSPICE 12-state mapping
    OutputTable big;
    big.plotName = "Transient Analysis";
    big.scaleName = "time";
    big.scale = {0.0, 1e-9, 2e-9};
    for (int i = 0; i < 100; ++i) {
        double v0 = (i == 0) ? -0.0 : (i % 2 ? 0.0 : 1.5);
        double v1 = (i == 0) ? std::numeric_limits<double>::quiet_NaN() : (i % 2 ? 1.5 : 0.0);
        big.columns.push_back({"v(n" + std::to_string(i) + ")", "voltage", {v0, v1, 0.2}, false});
    }
    std::vector<std::string> dnodes = {"d0", "d1"};
    std::vector<VcdDigitalEvent> devents = {
        {0.0, 0, "0s"}, {0.0, 1, "Us"},
        {1e-9, 0, "1r"}, {1e-9, 1, "Uz"},
        {2e-9, 0, "0z"}, {2e-9, 1, "1s"},
    };
    VcdOptions vopts;
    vopts.threshold = 0.9;
    vopts.date = std::string("2026-12-27");
    std::ostringstream vs;
    // Skip NaN real value at t=1ns in strict finite check by using finite big table for real + separate NaN thresh test
    big.columns[0].values[1] = 0.0;
    writeVcd(vs, big, dnodes, devents, vopts);
    std::cout << "VCD_BIG_BEGIN\n" << vs.str() << "VCD_BIG_END\n";
    assert(vs.str().find("r-0 ") == std::string::npos);

    // Threshold NaN -> x check
    OutputTable nanTbl;
    nanTbl.scaleName = "time";
    nanTbl.scale = {0.0, 1e-9};
    nanTbl.columns = {{"v(q)", "voltage", {std::numeric_limits<double>::quiet_NaN(), 1.2}, false}};
    VcdOptions nanOpts;
    nanOpts.includeAnalog = false;
    nanOpts.threshold = 0.5;
    std::ostringstream nvs;
    writeVcd(nvs, nanTbl, {}, {}, nanOpts);
    assert(nvs.str().find("x!\n") != std::string::npos && nvs.str().find("1!\n") != std::string::npos);

    // formatDiagnostics: structured r.convergence + solverProvenance parsing
    SimulationResponseDTO resp;
    resp.converged = false;
    resp.backend = "cpu";
    resp.iterations = 42;
    resp.residual = 1.25e-2;
    resp.nodeNames = {"in", "mid", "out"};
    resp.branchNames = {"v1"};
    resp.errorDetail = "Newton failed (gmin stepping, source stepping failed)";
    resp.solverProvenance = "Converged in 42 iterations using Newton-Raphson. Max KCL residual: 0.012500 A. "
                            "GMIN stepping applied. Source stepping applied. Failure: NO_CONVERGENCE. "
                            "Stagnation detected. Rank deficiency at row 2 (pivot=0.000000). GMIN=0.000001 applied to 3 nodes.";
    const std::string d1 = formatDiagnostics(resp, "dc");
    assert(d1.find("gmin_stepping=1 source_stepping=1") != std::string::npos);
    assert(d1.find("singular_row=2 singular_node=out") != std::string::npos);
    assert(d1.find("failure=NO_CONVERGENCE stagnation=1") != std::string::npos);
    assert(d1.find("gmin_injections=3") != std::string::npos);
    assert(d1.find("Stopped after 42 iterations") != std::string::npos);
    assert(d1.find("Converged in ") == std::string::npos);

    resp.convergence.method = "GMIN-NR";
    resp.convergence.rankDeficient = true;
    resp.convergence.rankDeficientNode = 3; // branch v1
    resp.convergence.smallestPivot = 1e-22;
    resp.convergence.worstNodeIndex = 2; // 1-based -> mid
    resp.convergence.worstNodeVoltage = 1.8;
    const std::string d2 = formatDiagnostics(resp, "tran");
    assert(d2.find("method=GMIN-NR") != std::string::npos);
    assert(d2.find("singular_row=3 singular_node=i(v1)") != std::string::npos);
    assert(d2.find("worst_node_index=2 worst_node=mid") != std::string::npos);
    return 0;
}
''')
        subprocess.run(
            [cxx, "-std=c++17", "-ffp-contract=off", f"-I{ROOT}", f"-I{ROOT}/engine_api", unit_cpp, lib, "-lpthread", "-ldl", "-o", unit_bin],
            check=True,
        )
        ur = subprocess.run([unit_bin], capture_output=True, text=True, check=True)
        m = re.search(r"VCD_BIG_BEGIN\n(.*)VCD_BIG_END\n", ur.stdout, re.S)
        assert m, "missing VCD_BIG output"
        ts2, vv2, vc2 = parse_and_validate_vcd(m.group(1))
        assert len(vv2) == 202, f"expected 202 VCD vars (100 real + 100 wire + 2 xspice), got {len(vv2)}"
        d0_id = next(vid for vid, v in vv2.items() if v[2] == "d0")
        d1_id = next(vid for vid, v in vv2.items() if v[2] == "d1")
        assert [b for _, b in vc2[d0_id]] == ["0", "1", "z"], f"bad d0 12-state map: {vc2[d0_id]}"
        assert [b for _, b in vc2[d1_id]] == ["x", "z", "1"], f"bad d1 12-state map: {vc2[d1_id]}"
        print("PASS C++ unit tests (PostProcEngine, deterministic/thread-safe raw, 0-row CSV/raw, 202-var VCD, XSPICE 12-state, diagnostics)")

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
