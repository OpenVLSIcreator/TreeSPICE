# TreeSPICE

**Tensor Recursive Elimination Engine.** A SPICE-class circuit simulator built on a contraction-tree direct solver,
with RF analyses and OSDI compact-model support. It is the simulation kernel of
[OpenVLSI](https://github.com/OpenVLSIcreator/OpenVLSI) and also builds as a standalone library and CLI.

> **Status: in development.** Results are checked against ngspice, Xyce and exact SymPy/mpmath references.
> Anything not listed under *Capabilities* is unsupported and fails with an explicit error rather than a silent
> approximation.

## How it solves

Each Newton step of the modified-nodal-analysis system is solved exactly by nested dissection: the circuit graph is
split into a tree, leaf blocks eliminate their internal unknowns in parallel, and each parent adds its children's dense
Schur complements (superposition at the shared boundary). Panel-blocked FP64 elimination runs on CPU (NEON by default,
opt-in SME2 via `TREESPICE_KERNEL=sme2`); an experimental FP32 GPU front LU (Dawn/WebGPU) is available behind
`-DTREESPICE_GPU=ON`. `.options hier` simulates very large repeated arrays through hierarchy (`docs/scale-s3.md`).

`.options fast` runs transients of large transistor circuits without a global matrix, on an Apple GPU (Metal) or every CPU
core: 200,000 switching BSIM4 transistors in 0.6 s, a RISC-V system from its layout in 22 s for 400 ns (`docs/fast.md`).

## Capabilities

- **Analyses:** `.op`, `.dc`, `.tran` (trapezoidal / variable-step Gear 2), `.ac`, `.noise`, `.sens`, `.tf`, `.pz`,
  `.stb`, `.sp`, `.xf`, `.pss`, `.pac`, `.pnoise`, `.hb`, `.hbnoise` (multi-tone), `.envlp`, `.disto`, `.dcmatch`,
  `.alter`, Monte Carlo, `.meas`.
- **Devices:** R/C/L, independent and behavioural sources, diodes, BJT, JFET, MOS levels 1–3/6, transmission lines
  (including LTRA), switches, XSPICE code models, and compiled models through OSDI 0.3/0.4 (BSIM3/4, BSIM-CMG,
  BSIM-SOI, PSP, HICUM, ...).
- **Research solvers (opt-in):** `TREESPICE_SOLVER=gmres_ir`, `TREESPICE_HB=jfnk`, shared-pole PDN solver
  (`--pdn-spx`), Gm/ID sizing tables (`--gmid-lut`), exponential integration (`--ei-sim`).
- **Output:** ngspice raw (binary/ASCII), CSV, VCD, structured convergence diagnostics.

## Build and test

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build
```

Reference suites live in `tests/` (`ngspice_diff`, `xyce_diff`, `refcheck`); see `tests/ngspice_diff/README.md`.
OSDI models are built by `tests/build_osdi.sh` (needs an OpenVAF-Reloaded checkout).

## Command line

```bash
build/treespice netlist.cir                 # batch run, prints results
build/treespice -r out.raw netlist.cir      # ngspice raw file
build/treespice --csv out.csv --vcd out.vcd netlist.cir
build/treespice --help
```

## Use as a library

```bash
cmake --install build --prefix ~/treespice   # bin/treespice, lib/libacutesim_engine.a, headers
```

Public API: `engine_api/` (`ISimulationEngine`, `SimulationSession`).

## Documentation

- `docs/fast.md`: the fast transient, its accuracy and its limits.
- [Public Benchmark Suite (28 circuits vs ngspice-47 KLU)](bench/public_suite/README.md)
- [Graduate Solver Course (Math & Code Deep-Dive)](docs/graduate-solver-course.md)
- [Datasets & OSDI Model Setup](docs/datasets.md)

## Layout

`math/` solvers and numerics · `solvers/` analyses · `physics/` device models · `netlist/` parser ·
`osdi/` compact-model loader · `infrastructure/` output and measurements · `engine_api/` public API · `cli/` ·
`tests/` · `bench/` · `docs/`

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
