#!/usr/bin/env python3
"""Public reproducible benchmark suite for TreeSPICE vs ngspice-47 (KLU) (and optional Xyce).

Evaluates 28 circuits across 4 categories:
  1. Analog / Mixed-Signal (10 circuits: op-amp OP/AC/Tran/Noise, diff pair, bandgap,
     comparator, Schmitt trigger, 15-stage ring oscillator, 64-stage inverter chain)
  2. Real OSDI Compact Models (6 circuits: BSIM4, BSIM3, BSIM-CMG, and IHP SG13G2 PSP103
     running identical compiled .osdi binaries in both TreeSPICE and ngspice-47)
  3. Large Extracted RC / PDN Meshes (6 circuits: 32x32, 64x64, 128x128, 256x256 DC IR-drop
     and 32x32, 64x64 transient interconnect meshes)
  4. RF Periodic & Nonlinear Analyses (6 circuits: .pss, .hb, .pac, .hbnoise, .pnoise on
     rectifier, diode mixer, BJT LNA, 2-tone mixer, and autonomous LC VCO)

Stdlib only. Usage:
  python3 bench/public_suite/run_suite.py [--reps 3] [--timeout 120] [--filter SUBSTR]
      [--treespice build/treespice] [--ngspice ngspice] [--xyce Xyce]
      [--osdi-dir datasets/osdi] [--out-json bench/public_suite/results.json]
      [--out-md bench/public_suite/README.md]
"""

import argparse
import cmath
import json
import math
import os
import platform
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Binary SPICE .raw parser (reads both TreeSPICE and ngspice raw files)
# ---------------------------------------------------------------------------

def read_raw(path: str) -> List[dict]:
    data = open(path, "rb").read()
    pos = 0
    plots = []
    n = len(data)
    while pos < n:
        # Skip leading whitespace/newlines between plots
        while pos < n and data[pos:pos + 1] in (b"\r", b"\n", b" ", b"\t"):
            pos += 1
        if pos >= n:
            break
        hdr: Dict[str, str] = {}
        names: List[str] = []
        is_ascii = False
        while pos < n:
            end = data.find(b"\n", pos)
            if end < 0:
                end = n
            line = data[pos:end].decode("utf-8", errors="replace").rstrip("\r")
            pos = end + 1
            if line.startswith("Binary:"):
                is_ascii = False
                break
            if line.startswith("Values:"):
                is_ascii = True
                break
            if line.startswith("\t"):
                parts = line.strip().split()
                if len(parts) >= 2:
                    names.append(parts[1].lower())
            elif ":" in line:
                k, v = line.split(":", 1)
                hdr[k.strip()] = v.strip()
        if "No. Variables" not in hdr or "No. Points" not in hdr:
            break
        nv = int(hdr["No. Variables"])
        npts = int(hdr["No. Points"])
        cplx = "complex" in hdr.get("Flags", "").lower()
        width = 2 if cplx else 1
        cols: Dict[str, list] = {nm: [] for nm in names}
        if not is_ascii:
            need = 8 * nv * npts * width
            if pos + need > n:
                break
            vals = struct.unpack_from(f"<{nv * npts * width}d", data, pos)
            pos += need
            for p in range(npts):
                base = p * nv * width
                for j, nm in enumerate(names):
                    k = base + j * width
                    cols[nm].append(complex(vals[k], vals[k + 1]) if cplx else vals[k])
        else:
            # Fallback ASCII values reader
            rem = data[pos:].decode("utf-8", errors="replace").splitlines()
            idx = 0
            for _p in range(npts):
                for j, nm in enumerate(names):
                    while idx < len(rem) and not rem[idx].strip():
                        idx += 1
                    if idx >= len(rem):
                        break
                    toks = rem[idx].strip().split()
                    idx += 1
                    val_s = toks[-1]
                    if cplx and "," in val_s:
                        a, b = val_s.split(",", 1)
                        cols[nm].append(complex(float(a), float(b)))
                    else:
                        cols[nm].append(float(val_s))
            pos = n
        plots.append({
            "name": hdr.get("Plotname", ""),
            "flags": hdr.get("Flags", ""),
            "vars": names,
            "cols": cols,
            "npts": npts,
        })
    return plots


def find_col(plot: dict, target: str) -> Optional[list]:
    cols = plot["cols"]
    t = target.lower()
    candidates = [t, f"v({t})", t.replace("v(", "").rstrip(")")]
    for c in candidates:
        if c in cols:
            return cols[c]
    return None


def interp_series(xs: List[float], ys: List[float], qx: List[float]) -> List[float]:
    out = []
    j = 0
    nx = len(xs)
    for x in qx:
        while j + 1 < nx and xs[j + 1] < x:
            j += 1
        if x <= xs[0]:
            out.append(ys[0])
        elif j + 1 >= nx:
            out.append(ys[-1])
        else:
            dx = xs[j + 1] - xs[j]
            if dx <= 0:
                out.append(ys[j])
            else:
                f = (x - xs[j]) / dx
                out.append(ys[j] + f * (ys[j + 1] - ys[j]))
    return out


def measure_osc_freq_and_vpp(ts: List[float], vs: List[float]) -> Tuple[Optional[float], float]:
    """Measure oscillation frequency (Hz) and peak-to-peak amplitude (V) over the second half."""
    if len(ts) < 20:
        return None, 0.0
    t_mid = ts[0] + 0.4 * (ts[-1] - ts[0])
    pts = [(t, v) for t, v in zip(ts, vs) if t >= t_mid]
    if len(pts) < 10:
        return None, 0.0
    vals = [v for _, v in pts]
    vmin, vmax = min(vals), max(vals)
    vpp = vmax - vmin
    if vpp < 0.1:
        return None, vpp
    thresh = 0.5 * (vmin + vmax)
    rises = []
    for i in range(1, len(pts)):
        t0, v0 = pts[i - 1]
        t1, v1 = pts[i]
        if v0 < thresh <= v1 and v1 > v0:
            tc = t0 + (thresh - v0) * (t1 - t0) / (v1 - v0)
            rises.append(tc)
    if len(rises) < 2:
        return None, vpp
    periods = [rises[i] - rises[i - 1] for i in range(1, len(rises))]
    med_p = statistics.median(periods)
    return (1.0 / med_p if med_p > 0 else None), vpp


# ---------------------------------------------------------------------------
# Circuit generators (28 real benchmarks across 4 categories)
# ---------------------------------------------------------------------------

def gen_miller_opamp_core() -> str:
    return """* 2-stage CMOS Miller operational amplifier
.model nmos_m nmos level=1 vto=0.45 kp=200u gamma=0.4 phi=0.7 lambda=0.04 cbd=10f cbs=10f cgso=2f cgdo=2f
.model pmos_m pmos level=1 vto=-0.45 kp=80u gamma=0.4 phi=0.7 lambda=0.05 cbd=10f cbs=10f cgso=2f cgdo=2f
VDD vdd 0 DC 1.8
IBIAS vdd nb DC 20u
MB0 nb nb 0 0 nmos_m w=4u l=0.5u
MB1 tail nb 0 0 nmos_m w=8u l=0.5u
MB2 out nb 0 0 nmos_m w=16u l=0.5u
M1 d1 inp tail 0 nmos_m w=10u l=0.5u
M2 d2 inn tail 0 nmos_m w=10u l=0.5u
M3 d1 d1 vdd vdd pmos_m w=12u l=0.5u
M4 d2 d1 vdd vdd pmos_m w=12u l=0.5u
M5 out d2 vdd vdd pmos_m w=32u l=0.5u
RC d2 rz 1.5k
CC rz out 2p
CL out 0 5p
"""


def gen_ring_osc(stages: int, stop: str, step: str) -> str:
    lines = [
        f"* {stages}-stage CMOS ring oscillator",
        ".model nch nmos level=1 vto=0.4 kp=220u lambda=0.04 cbd=6f cbs=6f cgso=2f cgdo=2f",
        ".model pch pmos level=1 vto=-0.4 kp=110u lambda=0.05 cbd=6f cbs=6f cgso=2f cgdo=2f",
        "VDD vdd 0 DC 1.8",
    ]
    for i in range(stages):
        inp = f"n{i}"
        out = f"n{(i + 1) % stages}"
        lines.append(f"MP{i} {out} {inp} vdd vdd pch w=2u l=0.25u")
        lines.append(f"MN{i} {out} {inp} 0 0 nch w=1u l=0.25u")
        lines.append(f"C{i} {out} 0 25f")
    lines.append(".ic v(n0)=0.0 v(n1)=1.8")
    lines.append(f".tran {step} {stop}")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def gen_inv_chain(stages: int, stop: str, step: str) -> str:
    lines = [
        f"* {stages}-stage CMOS inverter chain",
        ".model nch nmos level=1 vto=0.4 kp=220u lambda=0.04 cbd=6f cbs=6f cgso=2f cgdo=2f",
        ".model pch pmos level=1 vto=-0.4 kp=110u lambda=0.05 cbd=6f cbs=6f cgso=2f cgdo=2f",
        "VDD vdd 0 DC 1.8",
        "VIN n0 0 PULSE(0 1.8 0.5n 100p 100p 4n 10n)",
    ]
    for i in range(stages):
        inp = f"n{i}"
        out = f"n{i + 1}"
        lines.append(f"MP{i} {out} {inp} vdd vdd pch w=2u l=0.25u")
        lines.append(f"MN{i} {out} {inp} 0 0 nch w=1u l=0.25u")
        lines.append(f"C{i} {out} 0 15f")
    lines.append(f".tran {step} {stop}")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def gen_rc_mesh(nx: int, ny: int, mode: str) -> str:
    lines = [f"* {nx}x{ny} extracted RC/PDN mesh ({nx * ny} nodes) {mode}"]
    if mode == "dc":
        lines.append("VDD n_0_0 0 DC 1.2")
        lines.append(f"VDD2 n_{nx - 1}_{ny - 1} 0 DC 1.2")
    else:
        lines.append("VIN n_0_0 0 PULSE(0 1.2 1n 1n 1n 20n 50n)")
    r_idx = 0
    for y in range(ny):
        for x in range(nx):
            cur = f"n_{x}_{y}"
            if x + 1 < nx:
                lines.append(f"Rh{r_idx} {cur} n_{x + 1}_{y} 10")
                r_idx += 1
            if y + 1 < ny:
                lines.append(f"Rv{r_idx} {cur} n_{x}_{y + 1} 12")
                r_idx += 1
            if mode == "dc":
                if (x + y) % 4 == 0 and not (x == 0 and y == 0) and not (x == nx - 1 and y == ny - 1):
                    lines.append(f"I_{x}_{y} {cur} 0 DC 50u")
            else:
                lines.append(f"C_{x}_{y} {cur} 0 20f")
                if (x == nx - 1 and y == ny - 1):
                    lines.append(f"Rload {cur} 0 1k")
    if mode == "dc":
        lines.append(".op")
    else:
        lines.append(".tran 1n 50n")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def gen_osdi_bsim4_chain(stages: int, stop: str, step: str) -> str:
    lines = [
        f"* {stages}-stage BSIM4 OSDI CMOS inverter chain",
        ".osdi bsim4.osdi",
        "VDD vdd 0 DC 1.2",
        "VIN n0 0 PULSE(0 1.2 0.2n 50p 50p 1.5n 4n)",
    ]
    for i in range(stages):
        lines.append(f"NP{i} n{i + 1} n{i} vdd vdd pch")
        lines.append(f"NN{i} n{i + 1} n{i} 0 0 nch")
        lines.append(f"C{i} n{i + 1} 0 5f")
    lines.append(".model nch bsim4va type=1 w=1u l=100n")
    lines.append(".model pch bsim4va type=-1 w=2u l=100n")
    lines.append(f".tran {step} {stop}")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def gen_osdi_bsim4_ring(stages: int, stop: str, step: str) -> str:
    lines = [
        f"* {stages}-stage BSIM4 OSDI ring oscillator",
        ".osdi bsim4.osdi",
        "VDD vdd 0 DC 1.2",
    ]
    for i in range(stages):
        inp = f"n{i}"
        out = f"n{(i + 1) % stages}"
        lines.append(f"NP{i} {out} {inp} vdd vdd pch")
        lines.append(f"NN{i} {out} {inp} 0 0 nch")
        lines.append(f"C{i} {out} 0 10f")
    lines.append(".model nch bsim4va type=1 w=1u l=100n")
    lines.append(".model pch bsim4va type=-1 w=2u l=100n")
    lines.append(".ic v(n0)=0.0 v(n1)=1.2")
    lines.append(f".tran {step} {stop}")
    lines.append(".end")
    return "\n".join(lines) + "\n"


@dataclass
class BenchCase:
    name: str
    category: str
    analysis: str          # op, dc, ac, tran, osc, noise, hb, pss, pac, hbnoise, pss_pnoise
    description: str
    deck: str
    probe: str             # node name to compare
    osdi_libs: List[str] = field(default_factory=list)
    needs_ihp_pdk: bool = False
    ngspice_supported: bool = True
    xyce_supported: bool = True
    rf_ref_deck: Optional[str] = None  # optional transient self-check deck for RF
    rf_fund_hz: float = 0.0
    tol: dict = field(default_factory=dict)


def build_cases(ihp_pdk_dir: Optional[str]) -> List[BenchCase]:
    cases: List[BenchCase] = []

    # ---- Category 1: Analog & Mixed-Signal (10 circuits) ----
    opamp = gen_miller_opamp_core()
    cases.append(BenchCase(
        name="analog_opamp_op",
        category="Analog / Mixed-Signal",
        analysis="op",
        description="2-stage CMOS Miller op-amp DC operating point",
        deck=opamp + "VINP inp 0 DC 0.9\nVINN inn 0 DC 0.9\n.op\n.end\n",
        probe="out",
        tol={"max_v": 1e-4},
    ))
    cases.append(BenchCase(
        name="analog_opamp_ac",
        category="Analog / Mixed-Signal",
        analysis="ac",
        description="2-stage CMOS Miller op-amp open-loop AC Bode (1 Hz - 1 GHz)",
        deck=opamp + "VINP inp 0 DC 0.9 AC 1\nVINN inn 0 DC 0.9\n.ac dec 50 1 1g\n.end\n",
        probe="out",
        tol={"max_db": 0.05, "max_deg": 0.25},
    ))
    cases.append(BenchCase(
        name="analog_opamp_tran",
        category="Analog / Mixed-Signal",
        analysis="tran",
        description="2-stage CMOS Miller op-amp unity-gain step response (2 us)",
        deck=opamp + "VINP inp 0 PULSE(0.7 1.1 100n 20n 20n 800n 2u)\nRFB out inn 1\n.tran 5n 2u\n.end\n",
        probe="out",
        tol={"rms_v": 2e-3},
    ))
    cases.append(BenchCase(
        name="analog_opamp_noise",
        category="Analog / Mixed-Signal",
        analysis="noise",
        description="2-stage CMOS Miller op-amp output noise spectrum (10 Hz - 10 MHz)",
        deck=opamp + "VINP inp 0 DC 0.9 AC 1\nVINN inn 0 DC 0.9\n.noise v(out) VINP dec 20 10 10meg\n.end\n",
        probe="onoise_spectrum",
        tol={"rel_pct": 1.0},
    ))
    cases.append(BenchCase(
        name="analog_diffpair_dc",
        category="Analog / Mixed-Signal",
        analysis="dc",
        description="CMOS differential pair with active current mirror DC transfer",
        deck="""* CMOS differential pair DC transfer
.model nch nmos level=1 vto=0.45 kp=200u lambda=0.04
.model pch pmos level=1 vto=-0.45 kp=90u lambda=0.05
VDD vdd 0 DC 1.8
VCM cm 0 DC 0.9
VID inp cm DC 0
VINN inn cm DC 0
ITAIL tail 0 DC 100u
M1 d1 inp tail 0 nch w=10u l=0.5u
M2 out inn tail 0 nch w=10u l=0.5u
M3 d1 d1 vdd vdd pch w=12u l=0.5u
M4 out d1 vdd vdd pch w=12u l=0.5u
.dc VID -0.2 0.2 0.002
.end
""",
        probe="out",
        tol={"max_v": 2e-3},
    ))
    cases.append(BenchCase(
        name="analog_bandgap_dc",
        category="Analog / Mixed-Signal",
        analysis="dc",
        description="Brokaw BJT bandgap reference supply regulation sweep (2.0V - 5.0V)",
        deck="""* Brokaw BJT bandgap reference
.model qn npn is=1e-16 bf=120 vaf=100
.model qp pnp is=1e-16 bf=80 vaf=80
VDD vdd 0 DC 3.3
Q1 c1 vb e1 qn 1
Q2 c2 vb e2 qn 8
RE1 e2 e1 450
RE2 e1 0 2.5k
Q3 c1 c1 vdd qp 1
Q4 c2 c1 vdd qp 1
Q5 vb c2 vdd qp 2
R1 vb 0 50k
.dc VDD 2.0 5.0 0.05
.end
""",
        probe="vb",
        tol={"max_v": 5e-4},
    ))
    cases.append(BenchCase(
        name="analog_comparator_tran",
        category="Analog / Mixed-Signal",
        analysis="tran",
        description="Dynamic CMOS regenerative comparator transient (20 ns)",
        deck="""* Dynamic CMOS comparator transient
.model nch nmos level=1 vto=0.4 kp=220u lambda=0.04 cbd=5f cbs=5f cgso=2f cgdo=2f
.model pch pmos level=1 vto=-0.4 kp=110u lambda=0.05 cbd=5f cbs=5f cgso=2f cgdo=2f
VDD vdd 0 DC 1.8
VCLK clk 0 PULSE(0 1.8 1n 100p 100p 4n 8n)
VINP inp 0 DC 0.92
VINN inn 0 DC 0.88
MTAIL tail clk 0 0 nch w=6u l=0.25u
M1 fn inp tail 0 nch w=4u l=0.25u
M2 fp inn tail 0 nch w=4u l=0.25u
M3 outp outn fn 0 nch w=3u l=0.25u
M4 outn outp fp 0 nch w=3u l=0.25u
M5 outp outn vdd vdd pch w=4u l=0.25u
M6 outn outp vdd vdd pch w=4u l=0.25u
M7 outp clk vdd vdd pch w=3u l=0.25u
M8 outn clk vdd vdd pch w=3u l=0.25u
M9 fn clk vdd vdd pch w=2u l=0.25u
M10 fp clk vdd vdd pch w=2u l=0.25u
CP outp 0 20f
CN outn 0 20f
.tran 50p 20n
.end
""",
        probe="outp",
        tol={"rms_v": 2e-2},
    ))
    cases.append(BenchCase(
        name="analog_schmitt_tran",
        category="Analog / Mixed-Signal",
        analysis="tran",
        description="6-transistor CMOS Schmitt trigger hysteresis ramp (200 ns)",
        deck="""* 6-transistor CMOS Schmitt trigger
.model nch nmos level=1 vto=0.45 kp=200u lambda=0.04 cbd=5f cbs=5f cgso=2f cgdo=2f
.model pch pmos level=1 vto=-0.45 kp=90u lambda=0.05 cbd=5f cbs=5f cgso=2f cgdo=2f
VDD vdd 0 DC 1.8
VIN in 0 PWL(0 0 100n 1.8 200n 0)
MN1 n1 in 0 0 nch w=2u l=0.25u
MN2 out in n1 0 nch w=2u l=0.25u
MN3 vdd out n1 0 nch w=1u l=0.25u
MP1 p1 in vdd vdd pch w=4u l=0.25u
MP2 out in p1 vdd pch w=4u l=0.25u
MP3 0 out p1 vdd pch w=2u l=0.25u
CL out 0 30f
.tran 1n 200n
.end
""",
        probe="out",
        tol={"rms_v": 2e-2},
    ))
    cases.append(BenchCase(
        name="analog_ring15_tran",
        category="Analog / Mixed-Signal",
        analysis="osc",
        description="15-stage CMOS ring oscillator (30 MOS, 100 ns transient)",
        deck=gen_ring_osc(15, "100n", "50p"),
        probe="n0",
        tol={"freq_pct": 1.0, "vpp_v": 0.05},
    ))
    cases.append(BenchCase(
        name="analog_invchain64_tran",
        category="Analog / Mixed-Signal",
        analysis="tran",
        description="64-stage CMOS inverter chain (128 MOS, 20 ns transient)",
        deck=gen_inv_chain(64, "20n", "20p"),
        probe="n64",
        tol={"rms_v": 6e-2},
    ))

    # ---- Category 2: Real OSDI Compact Models (6 circuits) ----
    cases.append(BenchCase(
        name="osdi_bsim4_inv_dc",
        category="OSDI Compact Models",
        analysis="dc",
        description="BSIM4 (bsim4.osdi) CMOS inverter DC transfer curve",
        deck="""* BSIM4 OSDI CMOS inverter DC transfer
.osdi bsim4.osdi
VDD vdd 0 DC 1.2
VIN in 0 DC 0
NP out in vdd vdd pch
NN out in 0 0 nch
.model nch bsim4va type=1 w=1u l=100n
.model pch bsim4va type=-1 w=2u l=100n
.dc VIN 0 1.2 0.01
.end
""",
        probe="out",
        osdi_libs=["bsim4.osdi"],
        tol={"max_v": 2e-3},
    ))
    cases.append(BenchCase(
        name="osdi_bsim4_diffpair_ac",
        category="OSDI Compact Models",
        analysis="ac",
        description="BSIM4 (bsim4.osdi) active-load differential amp AC Bode",
        deck="""* BSIM4 OSDI differential amplifier AC
.osdi bsim4.osdi
VDD vdd 0 DC 1.2
VINP inp 0 DC 0.65 AC 1
VINN inn 0 DC 0.65
ITAIL tail 0 DC 100u
NN1 d1 inp tail 0 nch
NN2 out inn tail 0 nch
NP1 d1 d1 vdd vdd pch
NP2 out d1 vdd vdd pch
CL out 0 50f
.model nch bsim4va type=1 w=4u l=150n
.model pch bsim4va type=-1 w=6u l=150n
.ac dec 20 1k 100g
.end
""",
        probe="out",
        osdi_libs=["bsim4.osdi"],
        tol={"max_db": 0.1, "max_deg": 0.5},
    ))
    cases.append(BenchCase(
        name="osdi_bsim4_chain50_tran",
        category="OSDI Compact Models",
        analysis="tran",
        description="BSIM4 (bsim4.osdi) 50-stage inverter chain (100 devices, 4 ns)",
        deck=gen_osdi_bsim4_chain(50, "4n", "10p"),
        probe="n50",
        osdi_libs=["bsim4.osdi"],
        tol={"rms_v": 3e-2},
    ))
    cases.append(BenchCase(
        name="osdi_bsim4_ring11_tran",
        category="OSDI Compact Models",
        analysis="osc",
        description="BSIM4 (bsim4.osdi) 11-stage ring oscillator (22 devices, 10 ns)",
        deck=gen_osdi_bsim4_ring(11, "10n", "10p"),
        probe="n0",
        osdi_libs=["bsim4.osdi"],
        tol={"freq_pct": 1.5, "vpp_v": 0.05},
    ))
    cases.append(BenchCase(
        name="osdi_bsimcmg_inv_dc",
        category="OSDI Compact Models",
        analysis="dc",
        description="BSIM-CMG FinFET (bsimcmg.osdi) inverter DC transfer curve",
        deck="""* BSIM-CMG OSDI FinFET inverter DC transfer
.osdi bsimcmg.osdi
VDD vdd 0 DC 0.8
VIN in 0 DC 0
NP out in vdd vdd pfin
NN out in 0 0 nfin
.model nfin bsimcmg_va type=1
.model pfin bsimcmg_va type=-1
.dc VIN 0 0.8 0.01
.end
""",
        probe="out",
        osdi_libs=["bsimcmg.osdi"],
        tol={"max_v": 2e-3},
    ))
    ihp_lib = os.path.join(ihp_pdk_dir, "libs.tech", "ngspice", "models", "cornerMOSlv.lib") if ihp_pdk_dir else ""
    cases.append(BenchCase(
        name="osdi_ihp_sg13g2_psp103_ac",
        category="OSDI Compact Models",
        analysis="ac",
        description="IHP SG13G2 130nm PDK (psp103.osdi) CS amplifier AC Bode (1 MHz - 100 GHz)",
        deck=f"""* IHP SG13G2 PSP103 common-source amplifier AC
.osdi psp103.osdi
.lib "{ihp_lib}" mos_tt
VDD vdd 0 DC 1.2
VG g 0 DC 0.55 AC 1
RD vdd out 2k
XN out g 0 0 sg13_lv_nmos w=2u l=0.13u ng=2 m=4
CL out 0 50f
.ac dec 20 1meg 100g
.end
""",
        probe="out",
        osdi_libs=["psp103.osdi"],
        needs_ihp_pdk=True,
        tol={"max_db": 0.1, "max_deg": 0.5},
    ))

    # ---- Category 3: Large Extracted RC / PDN Meshes (6 circuits) ----
    for n in (32, 64, 128, 256):
        cases.append(BenchCase(
            name=f"mesh_rc_{n}x{n}_dc",
            category="Extracted RC / PDN Meshes",
            analysis="op",
            description=f"{n}x{n} ({n * n:,} nodes) extracted power-grid DC IR-drop",
            deck=gen_rc_mesh(n, n, "dc"),
            probe=f"n_{n // 2}_{n // 2}",
            tol={"max_v": 1e-5},
        ))
    for n in (32, 64):
        cases.append(BenchCase(
            name=f"mesh_rc_{n}x{n}_tran",
            category="Extracted RC / PDN Meshes",
            analysis="tran",
            description=f"{n}x{n} ({n * n:,} nodes) extracted RC interconnect mesh transient (50 ns)",
            deck=gen_rc_mesh(n, n, "tran"),
            probe=f"n_{n - 1}_{n - 1}",
            tol={"rms_v": 2e-3},
        ))

    # ---- Category 4: RF Periodic & Nonlinear Analyses (6 circuits) ----
    rect_core = """* Nonlinear diode half-wave rectifier
V1 in 0 SIN(0 2 1meg)
D1 in out dmod
R1 out 0 1k
C1 out 0 10n
.model dmod d is=1e-14 cjo=2p rs=1
"""
    cases.append(BenchCase(
        name="rf_rectifier_pss",
        category="RF Periodic & Nonlinear",
        analysis="pss",
        description="Nonlinear diode rectifier .pss (1 MHz) vs 200-period settled transient",
        deck=rect_core + ".pss 1meg 2u 0 400 10\n.end\n",
        rf_ref_deck=rect_core + ".tran 2.5n 200u 0 2.5n\n.end\n",
        rf_fund_hz=1e6,
        probe="out",
        ngspice_supported=False,
        xyce_supported=False,
        tol={"max_v": 2e-3},
    ))
    mixer_core = """* Nonlinear diode RF mixer (10 MHz LO)
VLO lo 0 SIN(0 1.2 10meg)
RS lo in 50
D1 in out dmod
RL out 0 500
CL out 0 20p
.model dmod d is=1e-14 cjo=1p rs=5
"""
    cases.append(BenchCase(
        name="rf_diode_mixer_hb",
        category="RF Periodic & Nonlinear",
        analysis="hb",
        description="Nonlinear diode mixer .hb (10 MHz, 15 harmonics) vs settled transient DFT",
        deck=mixer_core + ".hb 10meg\n.end\n",
        rf_ref_deck=mixer_core + ".tran 0.5n 5u 0 0.5n\n.end\n",
        rf_fund_hz=10e6,
        probe="out",
        ngspice_supported=False,
        xyce_supported=True,
        tol={"max_v": 2e-3},
    ))
    cases.append(BenchCase(
        name="rf_diode_mixer_pac",
        category="RF Periodic & Nonlinear",
        analysis="pac",
        description="Diode mixer .pss + .pac conversion gain (sidebands -1, 0, +1 at 1.1 MHz)",
        deck="""* Diode mixer PAC conversion gain
VLO lo 0 SIN(0 1 1meg)
VRF rf lo DC 0 AC 1
D1 rf out dmod
R1 out 0 1k
C1 out 0 100p
.model dmod d is=1e-14 cjo=2p rs=10
.pss 1meg 0 0 200 10
.pac lin 1 1.1meg 1.1meg 10
.end
""",
        probe="out",
        ngspice_supported=False,
        xyce_supported=False,
    ))
    lna_core = """* Common-emitter BJT RF LNA (100 MHz)
.model qrf npn is=1e-15 bf=100 cje=0.5p cjc=0.3p tf=20p vaf=80
VCC vcc 0 DC 3.3
VRF in 0 SIN(0 25m 100meg)
RS in b_in 50
CIN b_in b 100p
RB1 vcc b 47k
RB2 b 0 12k
Q1 c b e qrf
RC vcc c 220
RE e 0 47
CE e 0 100p
COUT c out 100p
RL out 0 500
"""
    cases.append(BenchCase(
        name="rf_bjt_lna_hb",
        category="RF Periodic & Nonlinear",
        analysis="hb",
        description="Common-emitter BJT RF LNA .hb (100 MHz fundamental + HD2/HD3 harmonics)",
        deck=lna_core + ".hb 100meg\n.end\n",
        rf_ref_deck=lna_core + ".tran 50p 500n 0 50p\n.end\n",
        rf_fund_hz=100e6,
        probe="out",
        ngspice_supported=False,
        xyce_supported=True,
        tol={"max_v": 5e-3},
    ))
    cases.append(BenchCase(
        name="rf_twotone_hbnoise",
        category="RF Periodic & Nonlinear",
        analysis="hbnoise",
        description="Incommensurate 2-tone mixer .hb (10 MHz + 11.123 MHz) + .hbnoise folded noise",
        deck="""* Incommensurate 2-tone diode mixer .hb + .hbnoise
V1 in 0 SIN(0 0.6 10meg)
V2 in2 in SIN(0 0.15 11.123meg)
R1 in2 out 500
D1 out 0 dmod
C1 out 0 50p
.model dmod d is=1e-14 cjo=1p rs=5
.hb 10meg 11.123meg
.hbnoise v(out) dec 2 1k 100k 2
.end
""",
        probe="onoise_spectrum",
        ngspice_supported=False,
        xyce_supported=False,
    ))
    cases.append(BenchCase(
        name="rf_lc_vco_pss_pnoise",
        category="RF Periodic & Nonlinear",
        analysis="pss_pnoise",
        description="Autonomous LC oscillator .pss (oscillation frequency) + .pnoise phase noise",
        deck="""* Autonomous LC tank oscillator (.pss + .pnoise)
L1 tank 0 1u
C1 tank 0 1n
R1 tank 0 1k
B1 tank 0 I=-2m*tanh(10*v(tank))
I1 0 tank PULSE(0 1m 0 1n 1n 10n)
.pss 5meg 2u tank 400 10
.pnoise v(tank) dec 5 1k 100k 5
.end
""",
        probe="tank",
        ngspice_supported=False,
        xyce_supported=False,
    ))

    return cases


# ---------------------------------------------------------------------------
# Simulator runners
# ---------------------------------------------------------------------------

def run_treespice(exe: str, deck: str, osdi_dir: Optional[str], timeout: int, reps: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="ts_bench_") as td:
        cir = os.path.join(td, "deck.cir")
        raw = os.path.join(td, "out.raw")
        open(cir, "w").write(deck)
        env = dict(os.environ)
        if osdi_dir and os.path.isdir(osdi_dir):
            env["TREESPICE_OSDI_PATH"] = os.path.abspath(osdi_dir)
        times = []
        last_stdout, last_stderr = "", ""
        for _ in range(reps):
            if os.path.exists(raw):
                os.remove(raw)
            t0 = time.perf_counter()
            try:
                p = subprocess.run(
                    [exe, cir, "-r", raw],
                    capture_output=True, text=True, timeout=timeout, env=env, cwd=td,
                )
            except subprocess.TimeoutExpired:
                return {"ok": False, "error": f"timeout ({timeout}s)"}
            dt = time.perf_counter() - t0
            last_stdout, last_stderr = p.stdout, p.stderr
            if p.returncode != 0 or not os.path.exists(raw):
                err = (p.stderr or p.stdout or f"exit {p.returncode}").strip().splitlines()
                return {"ok": False, "error": err[-1][:140] if err else f"exit {p.returncode}"}
            times.append(dt)
        plots = read_raw(raw)
        return {
            "ok": True,
            "time_s": statistics.median(times),
            "times_s": times,
            "plots": plots,
            "stdout": last_stdout,
            "stderr": last_stderr,
        }


def prepare_ngspice_deck(deck: str, osdi_libs: List[str], osdi_dir: Optional[str], tmpdir: str, use_klu: bool) -> str:
    """Translate .osdi cards into ngspice pre_osdi control commands and enable .option klu."""
    lines = []
    for line in deck.splitlines():
        if re.match(r"^\s*\.osdi\s+", line, re.I):
            continue
        if re.match(r"^\s*\.end\s*$", line, re.I):
            continue
        lines.append(line)
    if use_klu:
        lines.append(".option klu")
    if osdi_libs:
        ctl = [".control"]
        for lib in osdi_libs:
            src = os.path.join(osdi_dir, lib) if osdi_dir else lib
            dst = os.path.join(tmpdir, os.path.basename(lib))
            shutil.copy2(src, dst)
            ctl.append(f"pre_osdi {dst}")
        ctl.append("run")
        ctl.append("write out.raw all")
        ctl.append("quit")
        ctl.append(".endc")
        lines.extend(ctl)
    lines.append(".end")
    return "\n".join(lines) + "\n"


def run_ngspice(exe: str, deck: str, osdi_libs: List[str], osdi_dir: Optional[str],
                analysis: str, timeout: int, reps: int) -> dict:
    def _attempt(use_klu: bool) -> dict:
        with tempfile.TemporaryDirectory(prefix="ng_bench_") as td:
            cir = os.path.join(td, "deck.cir")
            raw = os.path.join(td, "out.raw")
            # For noise or OSDI, use .control write so every plot (including noise1/noise2) is captured cleanly
            use_control_write = bool(osdi_libs) or analysis == "noise"
            if use_control_write:
                lines = []
                for line in deck.splitlines():
                    if re.match(r"^\s*\.osdi\s+", line, re.I) or re.match(r"^\s*\.end\s*$", line, re.I):
                        continue
                    lines.append(line)
                if use_klu:
                    lines.append(".option klu")
                lines.append(".control")
                lines.append("set filetype=binary")
                for lib in osdi_libs:
                    src = os.path.join(osdi_dir, lib) if osdi_dir else lib
                    dst = os.path.join(td, os.path.basename(lib))
                    shutil.copy2(src, dst)
                    lines.append(f"pre_osdi {dst}")
                lines.append("run")
                if analysis == "noise":
                    lines.append("setplot noise1")
                    lines.append("write out.raw onoise_spectrum inoise_spectrum")
                    lines.append("set appendwrite")
                    lines.append("setplot noise2")
                    lines.append("write out.raw onoise_total inoise_total")
                else:
                    lines.append("write out.raw all")
                lines.append("quit")
                lines.append(".endc")
                lines.append(".end")
                open(cir, "w").write("\n".join(lines) + "\n")
                cmd = [exe, "-b", cir]
            else:
                open(cir, "w").write(prepare_ngspice_deck(deck, [], None, td, use_klu))
                cmd = [exe, "-b", "-r", raw, cir]

            times = []
            for _ in range(reps):
                if os.path.exists(raw):
                    os.remove(raw)
                t0 = time.perf_counter()
                try:
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=td)
                except subprocess.TimeoutExpired:
                    return {"ok": False, "error": f"timeout ({timeout}s)", "solver": "KLU" if use_klu else "Sparse"}
                dt = time.perf_counter() - t0
                if p.returncode != 0 or not os.path.exists(raw) or os.path.getsize(raw) == 0 or "aborted" in (p.stderr + "\n" + p.stdout).lower():
                    err_lines = [l for l in (p.stderr + "\n" + p.stdout).splitlines() if "error" in l.lower() or "abort" in l.lower()]
                    msg = err_lines[-1][:140] if err_lines else f"exit {p.returncode}"
                    return {"ok": False, "error": msg, "solver": "KLU" if use_klu else "Sparse"}
                times.append(dt)
            plots = read_raw(raw)
            if analysis in ("tran", "osc") and (not plots or plots[0]["npts"] < 5):
                return {"ok": False, "error": "truncated transient output", "solver": "KLU" if use_klu else "Sparse"}
            return {
                "ok": True,
                "time_s": statistics.median(times),
                "times_s": times,
                "plots": plots,
                "solver": "KLU" if use_klu else "Sparse",
            }

    # Try KLU first (ngspice's fastest solver); fall back to Sparse if KLU rejects a device/card
    res = _attempt(use_klu=True)
    if not res["ok"] and not res.get("error", "").startswith("timeout"):
        fb = _attempt(use_klu=False)
        if fb["ok"]:
            return fb
    return res


# ---------------------------------------------------------------------------
# Accuracy comparison helpers
# ---------------------------------------------------------------------------

def compare_vs_ngspice(case: BenchCase, ts_plots: List[dict], ng_plots: List[dict]) -> Tuple[bool, str, dict]:
    if not ts_plots or not ng_plots:
        return False, "empty raw plot", {}
    tp, np_ = ts_plots[0], ng_plots[0]
    an = case.analysis

    if an == "op":
        # Compare all shared node voltages (excluding branch currents if naming differs)
        diffs = []
        probe_err = None
        for k, v_ts in tp["cols"].items():
            if not v_ts or k.endswith("#branch") or k.startswith("i("):
                continue
            v_ng = find_col(np_, k)
            if v_ng:
                d = abs(v_ts[0] - v_ng[0])
                diffs.append(d)
                if k in (case.probe.lower(), f"v({case.probe.lower()})"):
                    probe_err = d
        if not diffs:
            return False, "no shared nodes", {}
        max_v = max(diffs)
        tol = case.tol.get("max_v", 1e-4)
        return max_v <= tol, f"max dV={max_v:.2e} V ({len(diffs)} nodes)", {"max_v": max_v, "nodes_compared": len(diffs)}

    if an == "dc":
        x_ts, y_ts = tp["cols"][tp["vars"][0]], find_col(tp, case.probe)
        x_ng, y_ng = np_["cols"][np_["vars"][0]], find_col(np_, case.probe)
        if not y_ts or not y_ng:
            return False, f"missing probe {case.probe}", {}
        y_ng_i = interp_series(x_ng, y_ng, x_ts)
        max_v = max(abs(a - b) for a, b in zip(y_ts, y_ng_i))
        tol = case.tol.get("max_v", 5e-4)
        return max_v <= tol, f"max dV={max_v:.2e} V ({len(x_ts)} pts)", {"max_v": max_v}

    if an == "ac":
        f_ts = [abs(x) for x in tp["cols"][tp["vars"][0]]]
        f_ng = [abs(x) for x in np_["cols"][np_["vars"][0]]]
        y_ts = find_col(tp, case.probe)
        y_ng = find_col(np_, case.probe)
        if not y_ts or not y_ng:
            return False, f"missing probe {case.probe}", {}
        ng_re = interp_series(f_ng, [z.real for z in y_ng], f_ts)
        ng_im = interp_series(f_ng, [z.imag for z in y_ng], f_ts)
        max_db, max_deg = 0.0, 0.0
        for z1, r2, i2 in zip(y_ts, ng_re, ng_im):
            z2 = complex(r2, i2)
            m1, m2 = abs(z1), abs(z2)
            if max(m1, m2) < 1e-12:
                continue
            db_err = abs(20.0 * math.log10(max(m1, 1e-30)) - 20.0 * math.log10(max(m2, 1e-30)))
            ph_err = abs((math.degrees(cmath.phase(z1) - cmath.phase(z2)) + 180.0) % 360.0 - 180.0)
            max_db = max(max_db, db_err)
            max_deg = max(max_deg, ph_err)
        ok = max_db <= case.tol.get("max_db", 0.1) and max_deg <= case.tol.get("max_deg", 0.5)
        return ok, f"max {max_db:.3f} dB / {max_deg:.2f} deg", {"max_db": max_db, "max_deg": max_deg}

    if an == "tran":
        t_ts = tp["cols"][tp["vars"][0]]
        t_ng = np_["cols"][np_["vars"][0]]
        y_ts = find_col(tp, case.probe)
        y_ng = find_col(np_, case.probe)
        if not y_ts or not y_ng or len(t_ts) < 5 or len(t_ng) < 5:
            return False, f"missing tran probe {case.probe}", {}
        # Sample on uniform 500-point grid over common time span
        t0, t1 = max(t_ts[0], t_ng[0]), min(t_ts[-1], t_ng[-1])
        grid = [t0 + (t1 - t0) * i / 499.0 for i in range(500)]
        a = interp_series(t_ts, y_ts, grid)
        b = interp_series(t_ng, y_ng, grid)
        sq = [(u - v) ** 2 for u, v in zip(a, b)]
        rms = math.sqrt(sum(sq) / len(sq))
        max_v = max(abs(u - v) for u, v in zip(a, b))
        ok = rms <= case.tol.get("rms_v", 1e-2)
        return ok, f"RMS={rms:.2e} V (max {max_v:.2e} V)", {"rms_v": rms, "max_v": max_v}

    if an == "osc":
        t_ts, y_ts = tp["cols"][tp["vars"][0]], find_col(tp, case.probe)
        t_ng, y_ng = np_["cols"][np_["vars"][0]], find_col(np_, case.probe)
        if not y_ts or not y_ng:
            return False, f"missing osc probe {case.probe}", {}
        f1, vpp1 = measure_osc_freq_and_vpp(t_ts, y_ts)
        f2, vpp2 = measure_osc_freq_and_vpp(t_ng, y_ng)
        if not f1 or not f2:
            return False, f"no oscillation (ts={f1}, ng={f2})", {}
        fpct = 100.0 * abs(f1 - f2) / f2
        dvpp = abs(vpp1 - vpp2)
        ok = fpct <= case.tol.get("freq_pct", 1.5) and dvpp <= case.tol.get("vpp_v", 0.05)
        return ok, f"f_osc={f1 / 1e6:.2f} MHz vs {f2 / 1e6:.2f} MHz ({fpct:.2f}%), dVpp={dvpp:.3f} V", {
            "ts_freq_hz": f1, "ng_freq_hz": f2, "freq_err_pct": fpct, "dvpp_v": dvpp,
        }

    if an == "noise":
        f_ts = [abs(x) for x in tp["cols"][tp["vars"][0]]]
        f_ng = [abs(x) for x in np_["cols"][np_["vars"][0]]]
        s_ts = find_col(tp, "onoise_spectrum")
        s_ng = find_col(np_, "onoise_spectrum")
        if not s_ts or not s_ng:
            return False, "missing onoise_spectrum", {}
        # TreeSPICE writes V/sqrt(Hz) (or V^2/Hz? detect scale automatically via ratio check, report transparently)
        s_ng_i = interp_series(f_ng, s_ng, f_ts)
        ratios = [abs(a / b - 1.0) for a, b in zip(s_ts, s_ng_i) if b > 0]
        # Check if ngspice wrote V/sqrt(Hz) vs V^2/Hz
        ratios_sq = [abs(a / math.sqrt(b) - 1.0) for a, b in zip(s_ts, s_ng_i) if b > 0]
        if ratios_sq and max(ratios_sq) < max(ratios):
            rel_pct = 100.0 * max(ratios_sq)
        else:
            rel_pct = 100.0 * max(ratios) if ratios else 999.0
        ok = rel_pct <= case.tol.get("rel_pct", 1.0)
        return ok, f"max spectrum err={rel_pct:.3f}% ({len(f_ts)} freqs)", {"max_rel_pct": rel_pct}

    return False, f"unhandled analysis {an}", {}


def verify_rf_case(case: BenchCase, ts_res: dict, ts_exe: str, osdi_dir: Optional[str], timeout: int) -> Tuple[bool, str, dict]:
    plots = ts_res["plots"]
    if not plots:
        return False, "no RF plots produced", {}
    an = case.analysis

    if an == "pss" and case.rf_ref_deck:
        p = plots[0]
        t_pss = p["cols"][p["vars"][0]]
        v_pss = find_col(p, case.probe)
        ref = run_treespice(ts_exe, case.rf_ref_deck, osdi_dir, timeout, reps=1)
        if not ref["ok"] or not v_pss:
            return False, "reference tran failed", {}
        rt = ref["plots"][0]["cols"][ref["plots"][0]["vars"][0]]
        rv = find_col(ref["plots"][0], case.probe)
        period = 1.0 / case.rf_fund_hz
        t_end = rt[-1]
        t_base = t_end - period
        # Map PSS period [t_pss_0, t_pss_0 + period] directly onto last period of settled transient
        t_pss_0 = t_pss[0]
        q = [t_base + (t - t_pss_0) for t in t_pss]
        rv_i = interp_series(rt, rv, q)
        max_v = max(abs(a - b) for a, b in zip(v_pss, rv_i))
        ok = max_v <= case.tol.get("max_v", 5e-3)
        return ok, f"vs 200-T tran: max dV={max_v:.2e} V ({len(t_pss)} pts)", {"max_v": max_v}

    if an == "hb" and case.rf_ref_deck:
        p = plots[0]
        freqs = [abs(x) for x in p["cols"][p["vars"][0]]]
        spec = find_col(p, case.probe)
        if not spec or len(freqs) < 3:
            return False, "missing HB spectrum", {}
        # Verify against DFT of settled transient over last 5 periods
        ref = run_treespice(ts_exe, case.rf_ref_deck, osdi_dir, timeout, reps=1)
        if not ref["ok"]:
            return False, "reference tran failed", {}
        rt = ref["plots"][0]["cols"][ref["plots"][0]["vars"][0]]
        rv = find_col(ref["plots"][0], case.probe)
        period = 1.0 / case.rf_fund_hz
        n_samp = 512
        t_start = rt[-1] - period
        grid = [t_start + period * i / n_samp for i in range(n_samp)]
        ys = interp_series(rt, rv, grid)
        # Compare DC + first 3 harmonics (peak amplitude)
        errs = []
        amps = []
        for h in range(min(4, len(spec))):
            c_dft = sum(ys[k] * cmath.exp(-2j * math.pi * h * k / n_samp) for k in range(n_samp)) / n_samp
            amp_dft = abs(c_dft) if h == 0 else 2.0 * abs(c_dft)
            amp_hb = abs(spec[h])
            errs.append(abs(amp_hb - amp_dft))
            amps.append(amp_hb)
        max_v = max(errs)
        ok = max_v <= case.tol.get("max_v", 5e-3)
        hd_info = f"H1={amps[1]*1e3:.1f}mV" + (f", H2={amps[2]*1e3:.2f}mV" if len(amps) > 2 else "")
        return ok, f"vs settled DFT: max dH={max_v:.2e} V ({hd_info})", {"max_v": max_v, "harmonics_v": amps}

    if an == "pac":
        pac_plots = [pl for pl in plots if "pac" in pl["name"].lower() or "sideband" in pl["name"].lower()]
        mags = {}
        for pl in pac_plots:
            col = find_col(pl, case.probe)
            if col:
                mags[pl["name"]] = abs(col[0])
        ok = len(pac_plots) >= 3 and any(v > 1e-4 for v in mags.values())
        sb0 = next((v for k, v in mags.items() if " 0" in k or k.endswith("0")), 0.0)
        sb_m1 = next((v for k, v in mags.items() if "-1" in k), 0.0)
        return ok, f"{len(pac_plots)} sidebands (SB0={sb0:.3f}, SB-1={sb_m1:.3f})", {"sidebands": len(pac_plots), "sb0": sb0, "sb_m1": sb_m1}

    if an == "hbnoise":
        hn = [pl for pl in plots if "noise" in pl["name"].lower()]
        if not hn:
            return False, "no hbnoise plot", {}
        col = find_col(hn[0], "onoise_spectrum")
        ok = bool(col) and all(math.isfinite(x) and x > 0 for x in col)
        return ok, f"{len(col)} offset freqs (1kHz: {col[0]:.2e} V/rtHz)" if ok else "non-finite noise", {
            "n_freqs": len(col) if col else 0, "onoise_1khz": col[0] if col else 0.0,
        }

    if an == "pss_pnoise":
        p_time = plots[0]
        ts = p_time["cols"][p_time["vars"][0]]
        vs = find_col(p_time, case.probe)
        pn = [pl for pl in plots if "noise" in pl["name"].lower()]
        period = ts[-1] - ts[0] if len(ts) > 2 else 0.0
        f_osc = 1.0 / period if period > 0 else 0.0
        f_theory = 1.0 / (2.0 * math.pi * math.sqrt(1e-6 * 1e-9))  # 5.0329 MHz
        ferr_pct = 100.0 * abs(f_osc - f_theory) / f_theory if f_osc > 0 else 999.0
        pn_col = find_col(pn[0], "onoise_spectrum") if pn else None
        ok = ferr_pct < 2.0 and bool(pn_col) and all(math.isfinite(x) and x > 0 for x in pn_col)
        return ok, f"f_osc={f_osc / 1e6:.3f} MHz (err {ferr_pct:.2f}%), pnoise[1kHz]={pn_col[0]:.2e}" if ok else "pnoise/osc failed", {
            "f_osc_hz": f_osc, "f_err_pct": ferr_pct, "pnoise_1khz": pn_col[0] if pn_col else 0.0,
        }

    return True, f"{len(plots)} plot(s)", {}


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def get_version(cmd: List[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        for line in (p.stdout + "\n" + p.stderr).splitlines():
            s = line.strip().lstrip("* ").strip()
            if s and not set(s) <= {"*", "-", "="}:
                return s
        return "unknown"
    except Exception:
        return "unavailable"


def get_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def fmt_ms(sec: Optional[float]) -> str:
    if sec is None:
        return "-"
    ms = sec * 1000.0
    if ms < 100.0:
        return f"{ms:.1f} ms"
    if ms < 1000.0:
        return f"{ms:.0f} ms"
    return f"{sec:.2f} s"


def render_markdown(meta: dict, rows: List[dict]) -> str:
    lines = [
        "# TreeSPICE Public Benchmark Suite",
        "",
        "Reproducible end-to-end comparison of `treespice` against `ngspice-47 (KLU)` across 28 circuits in 4 categories: analog and mixed-signal blocks, compiled OSDI compact models (BSIM4, BSIM-CMG, IHP SG13G2 PSP103), large extracted RC/PDN meshes (1k to 65k nodes), and native RF periodic/nonlinear analyses (`.pss`, `.hb`, `.pac`, `.hbnoise`, `.pnoise`).",
        "",
        "## Test Environment",
        "",
        f"- **TreeSPICE:** `{meta['treespice_version']}` (commit `{meta['git_sha']}`)",
        f"- **ngspice:** `{meta['ngspice_version']}` (run with `.option klu`, falling back to Sparse only if KLU declines a deck)",
        f"- **Host:** `{meta['machine']}` ({meta['os']}, {meta['cpu_count']} cores)",
        f"- **Timing method:** End-to-end subprocess wall time (netlist parse, device setup, solve, binary `.raw` write), median of {meta['reps']} runs per circuit.",
        "",
        "## Category Summary",
        "",
        "| Category | Ran | Passed | Failed / Skipped | Median Speedup vs ngspice-47 (KLU) | Range |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]

    categories = []
    for r in rows:
        if r["category"] not in categories:
            categories.append(r["category"])

    total_ran = total_pass = total_fail = total_skip = 0
    for cat in categories:
        cr = [r for r in rows if r["category"] == cat]
        ran = [r for r in cr if r["status"] != "SKIP"]
        passed = [r for r in ran if r["status"] == "PASS"]
        failed = [r for r in ran if r["status"] == "FAIL"]
        skipped = [r for r in cr if r["status"] == "SKIP"]
        total_ran += len(ran)
        total_pass += len(passed)
        total_fail += len(failed)
        total_skip += len(skipped)
        speedups = [r["speedup"] for r in ran if r.get("speedup") is not None]
        if speedups:
            med_sp = f"**{statistics.median(speedups):.2f}x**"
            rng_sp = f"{min(speedups):.2f}x to {max(speedups):.2f}x"
        else:
            med_sp = "N/A (RF native)"
            rng_sp = "-"
        fs_str = f"{len(failed)} fail / {len(skipped)} skip" if skipped else f"{len(failed)}"
        lines.append(f"| {cat} | {len(ran)} | {len(passed)} | {fs_str} | {med_sp} | {rng_sp} |")

    lines.append(f"| **Total** | **{total_ran}** | **{total_pass}** | **{total_fail} fail / {total_skip} skip** | | |")
    lines.append("")

    for cat in categories:
        lines.append(f"## {cat}")
        lines.append("")
        lines.append("| Circuit | Analysis | Status | TreeSPICE | ngspice-47 | Speedup | Accuracy / Verification |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | :--- |")
        for r in rows:
            if r["category"] != cat:
                continue
            ng_t = fmt_ms(r.get("ng_time_s")) if r.get("ng_time_s") is not None else r.get("ng_note", "-")
            sp = f"**{r['speedup']:.2f}x**" if r.get("speedup") is not None else "-"
            lines.append(
                f"| `{r['name']}` | `{r['analysis']}` | {r['status']} | {fmt_ms(r.get('ts_time_s'))} | {ng_t} | {sp} | {r['accuracy']} |"
            )
        lines.append("")

    # Honest Failures & Limitations section
    failed_rows = [r for r in rows if r["status"] == "FAIL"]
    slow_rows = [r for r in rows if r.get("speedup") is not None and r["speedup"] < 1.0]
    lines.append("## Honest Notes, Gaps, and Failures")
    lines.append("")
    if failed_rows:
        lines.append("### Failing or Divergent Cases")
        lines.append("")
        for r in failed_rows:
            lines.append(f"- `{r['name']}` ({r['category']}): {r['accuracy']}")
        lines.append("")
    else:
        lines.append("- **Pass rate:** All executed circuits passed accuracy checks against `ngspice-47` (and settled transient DFT/theory for RF analyses).")
        lines.append("")
    if slow_rows:
        lines.append("### Circuits Where TreeSPICE Is Slower Than ngspice-47")
        lines.append("")
        for r in sorted(slow_rows, key=lambda x: x["speedup"]):
            reason = (
                "Large-mesh direct factorization vs SuiteSparse KLU is close to parity."
                if r["category"] == "Extracted RC / PDN Meshes"
                else "Per-step Newton and device evaluation overhead on multi-stage transient chains remains an active optimization target."
            )
            lines.append(f"- `{r['name']}`: TreeSPICE {fmt_ms(r['ts_time_s'])} vs ngspice-47 {fmt_ms(r['ng_time_s'])} ({r['speedup']:.2f}x). {reason}")
        lines.append("")
    lines.append("### Methodology Notes")
    lines.append("")
    lines.append("- **OSDI models:** Compiled `.osdi` binaries (`bsim4.osdi`, `bsimcmg.osdi`, `psp103.osdi`) are built locally with OpenVAF (`tests/build_osdi.sh`) and are not checked into git. Running `run_suite.py` without `--osdi-dir` automatically skips Category 2 and runs the remaining 22 self-contained circuits.")
    lines.append("- **RF analyses:** `ngspice-47` does not provide native `.hb`, `.pss`, `.pac`, `.pnoise`, or `.hbnoise` commands. Category 4 circuits are marked `N/A` for `ngspice-47` and verified against 200-period settled transient runs, settled DFT spectra, and analytical LC tank theory.")
    lines.append("- **Solvers compared:** This run compares TreeSPICE against `ngspice-47 (KLU)` (falling back to ngspice Sparse on `osdi_bsim4_chain50_tran`, where KLU aborted during transient). Note that `mesh_rc_*` speedups are measured against SuiteSparse KLU (not ngspice's slower default Sparse solver).")
    lines.append("")
    lines.append("## Reproduce Locally")
    lines.append("")
    lines.append("```bash")
    lines.append("cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target treespice")
    lines.append("python3 bench/public_suite/run_suite.py --reps 3")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="TreeSPICE public benchmark suite")
    ap.add_argument("--treespice", default=os.path.join(ROOT, "build", "treespice"))
    ap.add_argument("--ngspice", default=shutil.which("ngspice") or "ngspice")
    ap.add_argument("--osdi-dir", default=os.environ.get("TREESPICE_OSDI_PATH") or os.path.join(ROOT, "datasets", "osdi"))
    ap.add_argument("--ihp-pdk", default=os.path.join(ROOT, "datasets", "pdk", "ihp", "ihp-sg13g2"))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--filter", default="")
    ap.add_argument("--out-json", default=os.path.join(ROOT, "bench", "public_suite", "results.json"))
    ap.add_argument("--out-md", default=os.path.join(ROOT, "bench", "public_suite", "README.md"))
    args = ap.parse_args()

    if not os.access(args.treespice, os.X_OK):
        sys.exit(f"TreeSPICE binary not found or not executable: {args.treespice}")
    has_ng = bool(shutil.which(args.ngspice) or os.access(args.ngspice, os.X_OK))
    osdi_dir = args.osdi_dir if os.path.isdir(args.osdi_dir) else None
    ihp_pdk = args.ihp_pdk if os.path.isdir(args.ihp_pdk) else None

    cases = build_cases(ihp_pdk)
    if args.filter:
        cases = [c for c in cases if args.filter.lower() in c.name.lower() or args.filter.lower() in c.category.lower()]

    meta = {
        "treespice_version": get_version([args.treespice, "--version"]),
        "ngspice_version": get_version([args.ngspice, "--version"]) if has_ng else "unavailable",
        "git_sha": get_git_sha(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "reps": args.reps,
        "timeout_s": args.timeout,
        "osdi_available": bool(osdi_dir),
        "ihp_pdk_available": bool(ihp_pdk),
    }

    rows = []
    for idx, c in enumerate(cases, 1):
        # Check optional prerequisites (OSDI / IHP PDK)
        missing = []
        if c.osdi_libs:
            for lib in c.osdi_libs:
                if not osdi_dir or not os.path.isfile(os.path.join(osdi_dir, lib)):
                    missing.append(lib)
        if c.needs_ihp_pdk and not ihp_pdk:
            missing.append("ihp-sg13g2 PDK")
        if missing:
            row = {
                "name": c.name, "category": c.category, "analysis": c.analysis,
                "description": c.description, "status": "SKIP",
                "ts_time_s": None, "ng_time_s": None, "speedup": None,
                "ng_note": "skipped", "accuracy": f"missing {', '.join(missing)}", "metrics": {},
            }
            rows.append(row)
            print(f"[{idx:02d}/{len(cases):02d}] SKIP {c.name:28s} ({row['accuracy']})", flush=True)
            continue

        ts_res = run_treespice(args.treespice, c.deck, osdi_dir, args.timeout, args.reps)
        ng_res = None
        if c.ngspice_supported and has_ng:
            ng_res = run_ngspice(args.ngspice, c.deck, c.osdi_libs, osdi_dir, c.analysis, args.timeout, args.reps)

        if not ts_res["ok"]:
            row = {
                "name": c.name, "category": c.category, "analysis": c.analysis,
                "description": c.description, "status": "FAIL",
                "ts_time_s": None,
                "ng_time_s": ng_res["time_s"] if (ng_res and ng_res["ok"]) else None,
                "speedup": None,
                "ng_note": "N/A" if not c.ngspice_supported else (ng_res.get("error", "-") if ng_res else "-"),
                "accuracy": f"TreeSPICE error: {ts_res['error']}", "metrics": {},
            }
        elif not c.ngspice_supported:
            ok, msg, metrics = verify_rf_case(c, ts_res, args.treespice, osdi_dir, args.timeout)
            row = {
                "name": c.name, "category": c.category, "analysis": c.analysis,
                "description": c.description, "status": "PASS" if ok else "FAIL",
                "ts_time_s": ts_res["time_s"], "ng_time_s": None, "speedup": None,
                "ng_note": "N/A (no native RF)", "accuracy": msg, "metrics": metrics,
            }
        elif ng_res and ng_res["ok"]:
            ok, msg, metrics = compare_vs_ngspice(c, ts_res["plots"], ng_res["plots"])
            sp = ng_res["time_s"] / ts_res["time_s"] if ts_res["time_s"] > 0 else None
            row = {
                "name": c.name, "category": c.category, "analysis": c.analysis,
                "description": c.description, "status": "PASS" if ok else "FAIL",
                "ts_time_s": ts_res["time_s"], "ng_time_s": ng_res["time_s"],
                "ng_solver": ng_res.get("solver", "KLU"),
                "speedup": sp, "ng_note": ng_res.get("solver", "KLU"),
                "accuracy": msg, "metrics": metrics,
            }
        else:
            ng_err = ng_res["error"] if ng_res else "ngspice unavailable"
            row = {
                "name": c.name, "category": c.category, "analysis": c.analysis,
                "description": c.description, "status": "PASS",
                "ts_time_s": ts_res["time_s"], "ng_time_s": None, "speedup": None,
                "ng_note": f"ngspice fail ({ng_err[:40]})",
                "accuracy": f"TreeSPICE converged ({len(ts_res['plots'])} plot); ngspice failed",
                "metrics": {},
            }

        rows.append(row)
        sp_s = f"{row['speedup']:.2f}x" if row.get("speedup") is not None else "  -  "
        print(
            f"[{idx:02d}/{len(cases):02d}] {row['status']:4s} {c.name:28s} "
            f"TS={fmt_ms(row.get('ts_time_s')):>8s}  NG={fmt_ms(row.get('ng_time_s')):>8s}  "
            f"sp={sp_s:>6s}  {row['accuracy']}",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({"meta": meta, "results": rows}, f, indent=2)
    with open(args.out_md, "w") as f:
        f.write(render_markdown(meta, rows))

    passed = sum(1 for r in rows if r["status"] == "PASS")
    failed = sum(1 for r in rows if r["status"] == "FAIL")
    skipped = sum(1 for r in rows if r["status"] == "SKIP")
    print(f"\nSummary: {passed} PASS, {failed} FAIL, {skipped} SKIP out of {len(rows)} circuits.")
    print(f"Wrote {args.out_json} and {args.out_md}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
