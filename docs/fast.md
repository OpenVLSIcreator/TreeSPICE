# The fast transient: `.options fast`

For circuits of transistors: a standard-cell block, a memory, a whole chip from its layout. The general transient factors one matrix of the whole circuit at every Newton step. This one has no such matrix, and runs on an Apple GPU (Metal), a browser's GPU (WebGPU, in OpenVLSI's web app) or every CPU core.

```
* an inverter chain
.options fast
...
.tran 10p 5n
```

`treespice --cpu` keeps it off the GPU. Without that it takes the GPU from 150,000 transistors on. There, on Apple's chips, whose GPU shares the CPU's memory, each step goes to the one that is faster at it: the GPU while much switches, the CPU while the chip mostly rests. The choice follows the work of the step before, so the same run gives the same answer. Two of the RISC-V systems below side by side take 16 s of steps so, 28 s on the GPU alone; a million transistors that all switch take 0.6 s, 4.5 s on the CPU alone.

## How it works

1. **Blocks.** Nodes joined through transistor channels and resistors are one block: a gate, a latch, a pass-transistor tree. A block too large to solve at once (the cells on a memory's bit line) is cut at the nodes most channels meet.
2. **Relaxation.** Every block is solved by Newton with its surroundings as the last sweep left them, all blocks at the same time, until no node moves. Over a step of about a picosecond a node's capacitance outweighs what couples blocks, so a few sweeps do.
3. **Only what moves.** A block is solved again only if a node it reads moved, or the charge others drive into it changed. A node that only drifts is carried on along its slope, once two solves in a row agree on that slope. A chip rests mostly: the RISC-V system below takes 0.4 evaluations a transistor a step while it runs, sweeps included, and a fiftieth of one with its clock stopped.
4. **Sampled transistors.** Every distinct transistor (model, size, bulk voltage) is sampled once from its own compiled model, currents and charges, 32 intervals across the supplies and on past them to where its junctions conduct. One whose drain and source turn out alike is sampled by half. The simulation interpolates.
5. **Wires.** A net's resistor network is reduced first: a node that settles in under 0.25 ps goes, its capacitance shared out so that delays stay (Sheehan's TICER).
6. **Steps.** Second-order BDF, one step for the whole circuit, with the error control of the general path (`reltol`). Each starts from a parabola through the last three points, or from a line where the two agree within the tolerance: a parabola makes seven times as much of what each point is off, and would keep a circuit at rest awake.

The sweep's arithmetic (`solvers/fast_kernel.h`) is one source for both: the CPU compiles it as C++, the GPU as Metal. The browser's shader is the same kernel in WGSL, and lives with the page (`web/studio/gpu.wgsl` in OpenVLSI). On the CPU the result has the same bits for any number of threads.

## Measured (M4 Pro, 2027-01-01, a laptop in use)

Against the general path at a tight tolerance, output edges through half the supply:

| | Fast, median | Fast, 90 % under | General at its defaults, median |
|---|---|---|---|
| 77 IHP SG13G2 standard cells (PSP103) | 0.35 ps | 0.61 ps | 0.30 ps |
| 77 SkyWater 130 standard cells (BSIM4) | 0.61 ps | 1.14 ps | |

The worst was 14.3 ps, on a scan flip-flop whose data and clock race; the general path at its defaults is 44 ps off there.

| | Fast | General | ngspice 47 (KLU) |
|---|---|---|---|
| 20,000 switching BSIM4 transistors, 1 ns | 0.16 s | 1.5 s | 10 s |
| 200,000 | 0.62 s | 16 s | 73 s |
| 1,000,000 | 2.5 s | | |
| A counter's layout with its wires, 1,420 transistors, 160 ns | 1.2 s | 15 s | |
| A RISC-V system's layout with its wires and memory, 124,702 transistors, 400 ns | 22 s | not done when stopped after 80 s | |

The same system running its program to the end, "Hello, world!" at its pins, 6.2 µs: 5.6 minutes.

The times are whole runs. Of the million transistors' 2.5 s, 0.6 s is solving, 0.3 s cutting the circuit into blocks and settling its start, and nearly all the rest reading the netlist. A million written as a foundry's kit writes them (`M` cards, `level=54`, with their areas) take 6.0 s.

## What it takes, and what it does not

- **Takes:** four-terminal transistors through OSDI (BSIM3, BSIM4, PSP, EKV, ...), MOS levels 1 to 6 without `TOX`, diodes, resistors, capacitors, current sources, voltage-controlled current sources (G), voltage sources that lead to ground through sources alone.
- **Hands on to the general solver, with a warning that names the reason:** everything else (inductors, E, F and H sources, bipolar transistors, JFETs, transmission lines, XSPICE devices, MOS levels 1 to 6 with `TOX`), saved device currents (`@m1[id]`, `.options savecurrents`), more than 32 nodes joined through resistors after the wires' reduction.
- **The start:** circuits of up to 64 nodes, and any with `.ic`, start from the general operating point. In larger ones every block that no loop feeds is solved at rest as the sources' levels reach it, gate after gate. Behind latches, whose state nothing gives, the order goes on from a guess, which a few rounds make consistent. The whole circuit then settles in time with its sources at rest. A latch nothing has set falls to one of its states, which may be the other one than elsewhere.
- **Approximations:** the samples' spacing, 32-bit arithmetic, a transistor's internal nodes followed without delay, wires reduced. Precision analog belongs on the general path.

## Settings

Environment variables, for measuring: `TREESPICE_FAST_STATS=1` (what it did), `TREESPICE_FAST_TOL` (2: the step's error, in `reltol` of the supply), `TREESPICE_FAST_SETTLE` (0.1 of that: how still a node is to count as settled), `TREESPICE_FAST_GRID` (32 intervals across the supplies), `TREESPICE_FAST_GPU` (from how many transistors on the GPU; 0 always), `TREESPICE_FAST_BUSY` (500000: from how many evaluations a step the GPU has it, where the two take turns).

`tests/fast_check.py` (in `ctest`) checks eight small circuits on both against the general path.
