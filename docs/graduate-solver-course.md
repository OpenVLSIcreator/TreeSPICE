# Graduate Course: TreeSPICE Numerical Methods & Solver Internals

This graduate-level reference pairs the mathematical theory of modern SPICE/RF/PDN simulation directly with TreeSPICE's C++17 source code.

---

## Module 1 — Modified Nodal Analysis (MNA) & Charge Conservation

**Theory:** Every circuit obeys Kirchhoff's Current Law (KCL) at non-reference nodes and constitutive branch relations for voltage-defined elements ($V$, $L$, $E$, $H$), forming a Differential-Algebraic Equation (DAE):

$$G\,\mathbf{x}(t) + \frac{d}{dt}\mathbf{q}(\mathbf{x}(t)) + \mathbf{f}_{\text{nl}}(\mathbf{x}(t)) = \mathbf{b}(t)$$

To preserve exact charge conservation across nonlinear MOS gate capacitances (Ward-Dutton partitioning), time integration must operate on terminal **charges** $\mathbf{q}(\mathbf{x})$ rather than $C(\mathbf{x})\dot{\mathbf{x}}$.

- **Source map:** `physics/stamps.h`, `physics/circuitsim.h`, `netlist/circuit.h`.
- **Lab exercise:** Inspect `stampResistor`, `stampCapacitor`, and `stampMosfet` in `physics/stamps.h`, then compare with `tests/test_engine_fixes.cpp`.

---

## Module 2 — Sparse Graphs, Contraction Trees & Blocked FP64 LU

**Theory:** Solving $J\Delta\mathbf{x} = -\mathbf{r}$ dominates circuit simulation. Flat sparse LU suffers from fill-in governed by graph treewidth $w$: a 2D $N$-node power mesh has $w = O(\sqrt{N})$, driving direct factorization cost to $O(N^{1.5})$ flops and $O(N\log N)$ fill.

TreeSPICE's contraction solver executes a 4-stage pipeline:
1. **MC64 Maximum-Product Matching** (`matchLargeDiagonal` in `math/contraction_solver.cpp`): permutes off-diagonal KVL pivots onto the diagonal via Johnson-reweighted shortest augmenting paths.
2. **Hub Separation + Quotient-Graph AMD / Nested Dissection** (`minDegreeFronts`, `Dissector`): separates high-degree supply rails into root fronts and builds supernodal elimination trees with CHOLMOD-style relaxed amalgamation.
3. **Dense Frontal Schur Complements & Panel-Blocked FP64 LU** (`math/contraction_solver.cpp`): eliminates interior pivot variables and accumulates dense update matrices $S = F_{22} - F_{21} F_{11}^{-1} F_{12}$ using cache-blocked NEON / opt-in Apple SME2 FP64 kernels (cutting 1M-node grid solves from 1.91s to 0.60s on Apple Silicon).
4. **Precision Reality Check (`math/emulated_f64.h`):** Ozaki INT8-to-FP64 emulation requires ~16 INT8 residue GEMMs; it wins on high-ratio INT8:FP64 tensor cores (e.g., Blackwell GPUs), whereas native FP64 NEON/SME2 wins on M4 Pro CPU.

- **Source map:** `math/contraction_solver.{h,cpp}`, `math/gpu_front_lu.{h,cpp}`, `math/worker_pool.h`, `math/emulated_f64.h`.

---

## Module 3 — Nonlinear DC & Homotopy Continuation

**Theory:** Damped Newton-Raphson iterates $J(\mathbf{x}_k)\Delta\mathbf{x}_k = -\mathbf{F}(\mathbf{x}_k)$ with exponential junction voltage limiting (`pnjlim`) to prevent `exp(v/V_T)` overflow. When bare Newton stalls (latches, Schmitt triggers, high-gain op-amps), TreeSPICE deploys continuation homotopies:
- **GMIN Stepping:** Shunts nonlinear nodes with decaying $G_{\min}$ conductance.
- **Source Stepping:** Ramps independent supplies $\alpha \in [0, 1]$ with adaptive backtracking.
- **Pseudo-Transient Continuation:** Appends artificial shunt capacitors/inductors and integrates to DC steady state.

- **Source map:** `solvers/circuitsim_solver.cpp`, `solvers/convergence_engine.h`, `infrastructure/simtrace.h`.

---

## Module 4 — Stiff DAE Time Integration & Exponential Integrators

**Theory:** Circuit time constants span $10^{-15}\,\text{s}$ (parasitics) to $10^{-3}\,\text{s}$ (bias/PLL lock).
- **Trapezoidal (2nd-order A-stable):** Zero numerical damping, $|R(-\infty)| = 1$ (can ring on discontinuous steps).
- **Variable-Step Gear2 / BDF2 (2nd-order L-stable):** $R(-\infty) = 0$, suppresses stiff ringing.
- **Milne LTE Controller:** Estimates local truncation error from predictor-corrector difference to adapt $h_n$.
- **Padé(4,4) Exponential Integrator (`math/ei_integrator.cpp`):** Integrates linear stiff subsystems $C\dot{x} + Gx = u(t)$ using exact matrix exponential $\varphi$-functions (`<1e-11` error at $10^4\times$ stiffness ratios).

- **Source map:** `math/integration_method.h`, `solvers/lte_controller.h`, `math/ei_integrator.{h,cpp}`.

---

## Module 5 — RF Periodic Steady-State, Harmonic Balance & Nonlinear Noise

**Theory:** High-$Q$ oscillators, mixers, and PLLs cannot rely solely on long transient integration.
- **Shooting PSS:** Solves the boundary-value problem $\mathbf{x}(T) = \mathbf{x}(0)$ using the monodromy sensitivity matrix $\partial \mathbf{x}(T)/\partial \mathbf{x}(0)$.
- **Multi-Tone Harmonic Balance (`solveHb`):** Transforms nonlinear time-domain currents/charges via Bluestein/multi-tone DFT into frequency-domain KCL residuals.
- **Matrix-Free AD-JFNK (`math/jfnk_hb.cpp`, `math/dual_vec.h`):** Evaluates exact directional Jacobian-vector products $J\mathbf{p} = \text{Im}(\mathbf{F}(\mathbf{x} + \varepsilon\mathbf{p}))$ using forward-mode dual numbers—zero finite-difference cancellation—inside GMRES.
- **LPTV Conversion Matrices (`.pac`, `.pnoise`, `.hbnoise`), Dynamic Envelope (`.envlp`), and Volterra Distortion (`.disto`).**

- **Source map:** `math/jfnk_hb.{h,cpp}`, `math/dual_vec.h`, `solvers/circuitsim_solver.cpp`.

---

## Module 6 — Toward Billion-Transistor Simulation: Krylov, MOR & Compression

**Theory:** Breaking the $O(N^{1.5})$ direct-LU wall on consumer hardware combines five algorithmic pillars (verified in TreeSPICE's research modules):
1. **Mixed-Precision GMRES with Iterative Refinement (`math/gmres_ir.cpp`):** Preconditioned Krylov with FP64 residual correction.
2. **Shared-Pole Exponential PDN + Woodbury ECO (`math/spx_solver.cpp`):** Dimensionless $a_m/(s + a_m)$ rational basis for GHz-accurate power-delivery transient analysis + rank-$k$ Woodbury incremental updates.
3. **Block Low-Rank ($H$-matrix) Compression (`math/blr_block.cpp`):** Truncated SVD / ACA low-rank off-diagonal frontal blocks for large 2D/3D meshes.
4. **Hierarchical Quotient Partitioning & Isomorphic Instancing (`netlist/hier_partition.h`):** Eliminates repeated SRAM/standard-cell subcircuits once via shared Schur complements.
5. **The Four Systems Walls:** PCIe host↔GPU streaming, BSIM compact-model SIMD/warp divergence, mixed-mode analog/digital time-step rollback synchronization, and waveform I/O compression.

---

## Module 7 — Compact Device Modeling & OSDI 0.3–0.5 ABI

**Theory:** Foundry models (BSIM4, BSIM-CMG FinFET/GAA, PSP103, HICUM2) are authored in **Verilog-A** and compiled by **OpenVAF** using automatic differentiation into shared `.osdi` libraries implementing the **OSDI C ABI** (`eval`, `load_jacobian_resist`, `load_jacobian_react`, `load_rhs`, `load_noise`).

- **Source map:** `osdi/osdi_abi.h`, `osdi/osdi_device.{h,cpp}`, `physics/device_physics.h`, `docs/datasets.md`.
- **Verification:** Run `ctest --test-dir build --output-on-failure` (all 13 C++ solver, math, RF, and deep-physics suites).
