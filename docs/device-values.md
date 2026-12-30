# Operating values of devices

What a device is doing at a solution: a transistor's threshold, conductances and capacitances, a diode's current. Checked against ngspice 47 by
`tests/device_values.py` (15 000 values, each within 0.1 %; a transient's within 2 % of its swing).

## One value: `@device[value]`

As ngspice: in `.save`, `.print` and `.meas`, alone or in an expression, for `.op`, `.dc`, `.tran` and `.ac` (there the operating point's).

```
.save all @m1[gm] @m.x1.m2[vth] @n.xamp.nm1[vdss]
.print dc @q1[ic] @m1[gm]/@m1[id]
.save @m1                      * every value of m1
.options savecurrents          * the terminal currents of every device
```

A device inside a subcircuit is its first letter, the path and its name: `m2` in `x1` is `@m.x1.m2`. A name the device has not is an error that lists
those it has. Nothing is evaluated for the devices that no card names.

**Which values.** The names and signs are ngspice's:

- **MOS levels 1, 2, 3, 6; diode; BJT; JFET; R, C, L, sources, switches:** the values its `show` lists. `von` and `vdsat` of a p device at these levels are negative, as in ngspice.
- **BSIM4 and BSIM3 cards:** ngspice's list (`vth`, `vdsat`, `gm`, `gds`, `gmbs`, `cgg`, ..., `capbd`), from the compiled model `tests/build_osdi.sh` makes.
  A library built before these values were added has only the common ones below: build it again.
- **Compiled (OSDI) models:** the model's own operating-point variables by their names (PSP: `vth`, `vdss`, `cgg`, `rout`; BSIM-CMG: `vth`, `vdssat`).

A name the model does not have but the table below does (`@n1[id]` of a PSP device) is the table's.

**Where this differs from ngspice, on purpose** (the harness holds these to the terminals' currents, or their finite differences):

- `m=` on a compiled model without a multiplier of its own: a current, conductance, charge or capacitance is the whole device's, and so is a resistance. ngspice gives one of the m.
- A transient's `id` (levels 1 to 6) and `ic`: the current into the terminal, all its capacitances' included. ngspice leaves the gate-drain capacitance out of
  `id`, the external base-collector and substrate ones out of `ic`.
- `is` of a BJT is the current into the substrate; `p` of a p device is positive when it takes power.
- `gm`, `gds`, `gmb` of levels 1, 2, 3 and 6 are the derivatives of the current. ngspice's formulas leave them with the body forward biased (all four), below threshold and with VMAX (2 and 3).

## Every device after an operating point: `.options savedevices`

An `.op` run then adds to its raw file a plot per kind of device, `Device Operating Points: mos` (`jfet`, `bjt`, `diode`), a point per device and a column per value:
about 220 bytes a transistor. Without `-r` the log has the tables. It applies to `.op` alone: a sweep or a transient saves what `.save` names. With `.step` or
`.options hier` it is refused.

- **Which device a point is:** column `device` is its number, and the plot's header has `Option: device<number> = <name>`, lines ngspice keeps as the plot's.
- **`savedevices=all`** adds the models' own values, `Device Operating Points: psp103va (own)`: PSP has 236 of them, 2 kB a transistor.

The columns of `mos` and `jfet` are the same whatever the model. All are the device's as its terminals show them, series resistances inside the model included;
NaN is what a model does not say (`vth` and `vdsat` of one with no such variable; the body's of a JFET).

| Column | What |
|---|---|
| `type` | 1 an n device, -1 a p one. Voltages and currents below are times this, so a p device reads as an n one |
| `rev` | 1: source and drain are exchanged (Vds < 0) |
| `id ig is ib` | current into the drain, gate, source, body |
| `vgs vds vbs` | between the terminals as named, whichever acts as the source |
| `vth vdsat` | the model's threshold (body effect and drain-induced lowering in it) and saturation voltage, for the terminals that act as source and drain |
| `gm gds gmb` | derivatives of the acting drain's current by the gate, that drain and the body |
| `cgg cgs cgd cgb cdd css cdb csb` | terminal capacitances, overlaps and junctions included: `cgg` is dQg/dVg, `cgs` is -dQg/dVs; d and s are the acting ones |

`bjt`: `type ic ib ie is vbe vbc vce gm go gpi gmu cbb cbe cbc ccc` between the terminals (gm = dIc/dVb, go = dIc/dVc, gpi = dIb/dVb, gmu = -dIb/dVc), so a
base resistance is in them, where `@q1[gm]` is the intrinsic device's. `diode`: `id vd gd cd`.

A run that did not ask pays nothing. In code: `solvers/device_values.h`; `SimulationResponseDTO::deviceTables`, `deviceNames`.
