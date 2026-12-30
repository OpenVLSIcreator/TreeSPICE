# TreeSPICE Public Benchmark Suite

Reproducible end-to-end comparison of `treespice` against `ngspice-47 (KLU)` across 28 circuits in 4 categories: analog and mixed-signal blocks, compiled OSDI compact models (BSIM4, BSIM-CMG, IHP SG13G2 PSP103), large extracted RC/PDN meshes (1k to 65k nodes), and native RF periodic/nonlinear analyses (`.pss`, `.hb`, `.pac`, `.hbnoise`, `.pnoise`).

## Test Environment

- **TreeSPICE:** `TreeSPICE 1.0-alpha` (commit `2648034`)
- **ngspice:** `ngspice-47 : Circuit level simulation program` (run with `.option klu`, falling back to Sparse only if KLU declines a deck)
- **Host:** `arm64` (Darwin 25.3.0, 14 cores)
- **Timing method:** End-to-end subprocess wall time (netlist parse, device setup, solve, binary `.raw` write), median of 3 runs per circuit.

## Category Summary

| Category | Ran | Passed | Failed / Skipped | Median Speedup vs ngspice-47 (KLU) | Range |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Analog / Mixed-Signal | 10 | 9 | 1 | **1.95x** | 0.37x to 3.23x |
| OSDI Compact Models | 6 | 6 | 0 | **2.57x** | 0.91x to 8.24x |
| Extracted RC / PDN Meshes | 6 | 6 | 0 | **1.03x** | 0.85x to 1.23x |
| RF Periodic & Nonlinear | 6 | 6 | 0 | N/A (RF native) | - |
| **Total** | **28** | **27** | **1 fail / 0 skip** | | |

## Analog / Mixed-Signal

| Circuit | Analysis | Status | TreeSPICE | ngspice-47 | Speedup | Accuracy / Verification |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `analog_opamp_op` | `op` | PASS | 3.1 ms | 10.1 ms | **3.23x** | max dV=6.10e-10 V (9 nodes) |
| `analog_opamp_ac` | `ac` | PASS | 9.2 ms | 11.3 ms | **1.23x** | max 0.000 dB / 0.00 deg |
| `analog_opamp_tran` | `tran` | PASS | 5.5 ms | 12.0 ms | **2.21x** | RMS=1.12e-05 V (max 1.37e-04 V) |
| `analog_opamp_noise` | `noise` | PASS | 6.1 ms | 11.0 ms | **1.81x** | max spectrum err=0.000% (121 freqs) |
| `analog_diffpair_dc` | `dc` | PASS | 5.0 ms | 10.7 ms | **2.13x** | max dV=7.14e-04 V (201 pts) |
| `analog_bandgap_dc` | `dc` | PASS | 3.7 ms | 10.4 ms | **2.81x** | max dV=5.71e-07 V (61 pts) |
| `analog_comparator_tran` | `tran` | PASS | 7.8 ms | 12.7 ms | **1.62x** | RMS=5.60e-03 V (max 5.00e-02 V) |
| `analog_schmitt_tran` | `tran` | PASS | 5.3 ms | 11.2 ms | **2.10x** | RMS=1.53e-02 V (max 3.11e-01 V) |
| `analog_ring15_tran` | `osc` | FAIL | 147 ms | 63.9 ms | **0.44x** | f_osc=519.73 MHz vs 514.08 MHz (1.10%), dVpp=0.000 V |
| `analog_invchain64_tran` | `tran` | PASS | 135 ms | 50.6 ms | **0.37x** | RMS=5.11e-02 V (max 5.22e-01 V) |

## OSDI Compact Models

| Circuit | Analysis | Status | TreeSPICE | ngspice-47 | Speedup | Accuracy / Verification |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `osdi_bsim4_inv_dc` | `dc` | PASS | 4.4 ms | 13.7 ms | **3.09x** | max dV=9.09e-04 V (121 pts) |
| `osdi_bsim4_diffpair_ac` | `ac` | PASS | 6.1 ms | 13.5 ms | **2.20x** | max 0.000 dB / 0.00 deg |
| `osdi_bsim4_chain50_tran` | `tran` | PASS | 133 ms | 121 ms | **0.91x** | RMS=1.04e-03 V (max 1.10e-02 V) |
| `osdi_bsim4_ring11_tran` | `osc` | PASS | 50.7 ms | 66.4 ms | **1.31x** | f_osc=1182.28 MHz vs 1182.29 MHz (0.00%), dVpp=0.000 V |
| `osdi_bsimcmg_inv_dc` | `dc` | PASS | 4.8 ms | 13.9 ms | **2.93x** | max dV=1.26e-04 V (81 pts) |
| `osdi_ihp_sg13g2_psp103_ac` | `ac` | PASS | 15.2 ms | 125 ms | **8.24x** | max 0.000 dB / 0.00 deg |

## Extracted RC / PDN Meshes

| Circuit | Analysis | Status | TreeSPICE | ngspice-47 | Speedup | Accuracy / Verification |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `mesh_rc_32x32_dc` | `op` | PASS | 15.5 ms | 18.7 ms | **1.20x** | max dV=2.80e-13 V (1024 nodes) |
| `mesh_rc_64x64_dc` | `op` | PASS | 49.4 ms | 44.3 ms | **0.90x** | max dV=9.01e-13 V (4096 nodes) |
| `mesh_rc_128x128_dc` | `op` | PASS | 189 ms | 174 ms | **0.92x** | max dV=1.61e-11 V (16384 nodes) |
| `mesh_rc_256x256_dc` | `op` | PASS | 793 ms | 901 ms | **1.14x** | max dV=6.17e-10 V (65536 nodes) |
| `mesh_rc_32x32_tran` | `tran` | PASS | 54.2 ms | 46.0 ms | **0.85x** | RMS=1.68e-03 V (max 1.15e-02 V) |
| `mesh_rc_64x64_tran` | `tran` | PASS | 221 ms | 272 ms | **1.23x** | RMS=1.56e-03 V (max 9.62e-03 V) |

## RF Periodic & Nonlinear

| Circuit | Analysis | Status | TreeSPICE | ngspice-47 | Speedup | Accuracy / Verification |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `rf_rectifier_pss` | `pss` | PASS | 11.9 ms | N/A (no native RF) | - | vs 200-T tran: max dV=4.98e-06 V (401 pts) |
| `rf_diode_mixer_hb` | `hb` | PASS | 7.2 ms | N/A (no native RF) | - | vs settled DFT: max dH=1.36e-04 V (H1=201.3mV, H2=109.35mV) |
| `rf_diode_mixer_pac` | `pac` | PASS | 14.0 ms | N/A (no native RF) | - | 21 sidebands (SB0=0.020, SB-1=0.020) |
| `rf_bjt_lna_hb` | `hb` | PASS | 6.2 ms | N/A (no native RF) | - | vs settled DFT: max dH=2.98e-04 V (H1=15.5mV, H2=3.41mV) |
| `rf_twotone_hbnoise` | `hbnoise` | PASS | 7.62 s | N/A (no native RF) | - | 5 offset freqs (1kHz: 2.88e-09 V/rtHz) |
| `rf_lc_vco_pss_pnoise` | `pss_pnoise` | PASS | 32.2 ms | N/A (no native RF) | - | f_osc=5.032 MHz (err 0.01%), pnoise[1kHz]=2.56e-14 |

## Honest Notes, Gaps, and Failures

### Failing or Divergent Cases

- `analog_ring15_tran` (Analog / Mixed-Signal): f_osc=519.73 MHz vs 514.08 MHz (1.10%), dVpp=0.000 V

### Circuits Where TreeSPICE Is Slower Than ngspice-47

- `analog_invchain64_tran`: TreeSPICE 135 ms vs ngspice-47 50.6 ms (0.37x). Per-step Newton and device evaluation overhead on multi-stage transient chains remains an active optimization target.
- `analog_ring15_tran`: TreeSPICE 147 ms vs ngspice-47 63.9 ms (0.44x). Per-step Newton and device evaluation overhead on multi-stage transient chains remains an active optimization target.
- `mesh_rc_32x32_tran`: TreeSPICE 54.2 ms vs ngspice-47 46.0 ms (0.85x). Large-mesh direct factorization vs SuiteSparse KLU is close to parity.
- `mesh_rc_64x64_dc`: TreeSPICE 49.4 ms vs ngspice-47 44.3 ms (0.90x). Large-mesh direct factorization vs SuiteSparse KLU is close to parity.
- `osdi_bsim4_chain50_tran`: TreeSPICE 133 ms vs ngspice-47 121 ms (0.91x). Per-step Newton and device evaluation overhead on multi-stage transient chains remains an active optimization target.
- `mesh_rc_128x128_dc`: TreeSPICE 189 ms vs ngspice-47 174 ms (0.92x). Large-mesh direct factorization vs SuiteSparse KLU is close to parity.

### Methodology Notes

- **OSDI models:** Compiled `.osdi` binaries (`bsim4.osdi`, `bsimcmg.osdi`, `psp103.osdi`) are built locally with OpenVAF (`tests/build_osdi.sh`) and are not checked into git. Running `run_suite.py` without `--osdi-dir` automatically skips Category 2 and runs the remaining 22 self-contained circuits.
- **RF analyses:** `ngspice-47` does not provide native `.hb`, `.pss`, `.pac`, `.pnoise`, or `.hbnoise` commands. Category 4 circuits are marked `N/A` for `ngspice-47` and verified against 200-period settled transient runs, settled DFT spectra, and analytical LC tank theory.
- **Solvers compared:** This run compares TreeSPICE against `ngspice-47 (KLU)` (falling back to ngspice Sparse on `osdi_bsim4_chain50_tran`, where KLU aborted during transient). Note that `mesh_rc_*` speedups are measured against SuiteSparse KLU (not ngspice's slower default Sparse solver).

## Reproduce Locally

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target treespice
python3 bench/public_suite/run_suite.py --reps 3
```
