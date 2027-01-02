#!/bin/sh
# Compile the Verilog-A models the ngspice harness loads through OSDI into datasets/osdi/
# (git-ignored, like the other datasets), plus IHP SG13G2's PSP103 when datasets/pdk/ihp
# holds that PDK, and BSIM-CMG 107 when BSIMCMG107_DIR is set. Needs OpenVAF-reloaded and its source tree,
# whose integration_tests/ hold the reference .va models:
#   OPENVAF_DIR=/path/to/OpenVAF [BSIMCMG107_DIR=/path/to/bsimcmg_107.0.0/code] tests/build_osdi.sh
set -eu
: "${OPENVAF_DIR:?set OPENVAF_DIR to an OpenVAF(-reloaded) checkout}"
OPENVAF="${OPENVAF:-$OPENVAF_DIR/target/release/openvaf-r}"
out="${OSDI_OUT:-$(cd "$(dirname "$0")/.." && pwd)/datasets/osdi}"
mkdir -p "$out"
# bsim4.va (Cogenda's port) differs from ngspice's b4set.c in three defaults: wk2 and wgamma1 are
# never set to 0 (the "wk1 = 0" line is duplicated where wk2 belongs), so a card that gives k2 or
# gamma1 without its W term bins against the -12345789 "not given" marker (QA3 BUG-1: 3-5x Id on
# most sky130 bins); and TNOM defaults to 25 C where ngspice uses 27 (BUG-2). It also defines
# __XYCE_VAMS__, whose I(a,b) <+ V(a,b)*g gate and body resistor branches OpenVAF compiles next to
# the else-branch's V(b,bi) <+ 0 collapses: rbodymod=1 had no effect (forward body current 4x
# native ngspice at Vb = 0.9 V); the V <+ I/g form matches native to 0.1 %. With source and drain exchanged (Vds < 0)
# the two shares of the gate-to-channel tunnelling current (IGCMOD) went to the wrong ends. And at a junction voltage of exactly 0 the junction's charge is the
# constant 0, so a source at its body's potential had no capacitance in .ac. Patched copy:
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
# The BSIM4 and BSIM3 ports declare no operating-point variables, so nothing could be read of a transistor's bias
# (.save @m1[vth], .options savedevices). opvars adds ngspice's, under its names and with its signs (upper case: "gm" is a node
# in bsim4.va): threshold and saturation voltage where the model works them out, then, before the overlap charges join
# and the exchanged source and drain are turned back, the channel's current, conductances and intrinsic capacitances.
# usage: opvars PREFIX GATE BULK IDS QBD QBS < model.va
opvars() {
  P=$1 G=$2 B=$3 IDS=$4 QBD=$5 QBS=$6 perl -0pe '
    BEGIN { my %u = (V => "VGS VDS VBS VTH VDSAT", A => "ID IBD IBS ISUB IGIDL IGISL IGS_ IGD_ IGB_ IGCS_ IGCD_", S => "GM GDS GMBS GBD GBS",
                     F => "CGG CGD CGS CGB CDG CDD CDS CDB CBG CBD CBS CBB CSG CSD CSS CSB CAPBD CAPBS", C => "QG QD QB QS");
            for my $k (sort keys %u) { $decl .= "    (* desc=\"$_\", units=\"$k\" *) real $_;\n" for split " ", $u{$k} } $decl =~ s/_;/;/g; $decl =~ s/_\"/\"/g }
    my ($p, $g, $b) = @ENV{qw(P G B)};
    my $d = sub { my ($name, $of) = @_;  # NAME<g d s b> = d(of)/dV of the acting terminals
      "${name}G = ${p}type * ddx($of, V($g)); ${name}B = ${p}type * ddx($of, V($b));\n        if (${p}mode > 0) begin ${name}D = ${p}type * ddx($of, V(di)); ${name}S = ${p}type * ddx($of, V(si)); end\n" .
      "        else begin ${name}D = ${p}type * ddx($of, V(si)); ${name}S = ${p}type * ddx($of, V(di)); end\n        " };
    my $at = "VGS = vgs; VDS = vds; VBS = vbs; ID = $ENV{IDS}; GM = ${p}type * ddx($ENV{IDS}, V($g)); GMBS = ${p}type * ddx($ENV{IDS}, V($b));\n" .
      "        if (${p}mode > 0) GDS = ${p}type * ddx($ENV{IDS}, V(di)); else GDS = ${p}type * ddx($ENV{IDS}, V(si));\n" .
      "        IBD = ${p}cbd; IBS = ${p}cbs; GBD = -${p}type * ddx(${p}cbd, V(di)); GBS = -${p}type * ddx(${p}cbs, V(si));\n" .
      "        CAPBD = -${p}type * ddx($ENV{QBD}, V(di)); CAPBS = -${p}type * ddx($ENV{QBS}, V(si));\n" .
      "        ISUB = Isub; IGIDL = Igidl; IGISL = Igisl; IGS = Igs; IGD = Igd; IGB = Igb; IGCS = Igcs; IGCD = Igcd;\n" .
      "        QG = qgate; QD = qdrn; QB = qbulk; QS = -(qgate + qdrn + qbulk);\n        " .
      $d->("CG", "qgate") . $d->("CD", "qdrn") . $d->("CB", "qbulk") .
      join(" ", map { "CS$_ = -(CG$_ + CD$_ + CB$_);" } qw(G D S B)) . "\n        ";
    s/\r\n/\n/g;
    s/^(\s*electrical d, ?g, ?s, ?b[^;]*;\n)/$1$decl/m or die "$p: opvar declaration no longer applies\n";
    s/(Vdsat = \(T1 - T3\) \/ T0;\s*end\b)/$1\n        VTH = Vth; VDSAT = Vdsat;/ or die "$p: vth, vdsat no longer apply\n";
    s/(if \(${p}mode > 0\) begin\s+if \(${p}\w*nqsMod == 0\) begin)/$at$1/ or die "$p: opvars no longer apply\n"'
}
perl -0pe 's/\r\n/\n/g;
           s/(if \(!BSIM4wk1Given\)\s*BSIM4wk1 = 0\.0;\s*)if \(!BSIM4wk1Given\)\s*BSIM4wk1 = 0\.0;/$1if (!BSIM4wk2Given) BSIM4wk2 = 0.0;\n            if (!BSIM4wgamma1Given) BSIM4wgamma1 = 0.0;/ or die "bsim4.va: wk2 default patch no longer applies\n";
           s/`define DEFAULT_TNOM 25\b/`define DEFAULT_TNOM 27/ or die "bsim4.va: TNOM patch no longer applies\n";
           s/(if\(BSIM4mode < 0\) begin\s*cdrain = - cdrain;)/$1 T0 = Igcs; Igcs = Igcd; Igcd = T0;/ or die "bsim4.va: exchanged gate current patch no longer applies\n";
           s/\((vb[sd]_jct) == 0\.0\)/($1 == 0.0 \&\& 0)/g == 2 or die "bsim4.va: junction charge patch no longer applies\n";
           s/^`define __XYCE_VAMS__[^\n]*$//m or die "bsim4.va: __XYCE_VAMS__ patch no longer applies\n"' \
  "$OPENVAF_DIR/integration_tests/BSIM4/bsim4.va" | opvars BSIM4 gi bi cdrain BSIM4qbd BSIM4qbs > "$tmp/bsim4.va"
"$OPENVAF" "$tmp/bsim4.va" -o "$out/bsim4.osdi"
"$OPENVAF" "$OPENVAF_DIR/integration_tests/BSIMCMG/bsimcmg.va" -o "$out/bsimcmg.osdi"
# BSIM-CMG 107.0.0 (module bsimcmg), the version the FinFET PDKs' cards are (ASAP7, ASAP5: LEVEL 72, VERSION 107),
# when BSIMCMG107_DIR names its code/ directory. The source is Xyce's copy (github.com/Xyce/Xyce,
# utils/ADMS/examples/bsimcmg_107.0.0/code): the BSIM team's equations, with type="instance" attributes. Xyce writes
# each attribute after its declaration and space-separated, and puts its own on the module line; the copy puts them
# in front, comma-separated (the standard's form) and drops the module's. EOTACC's lower bound 0.1n is
# 0.1 * 1e-9 = 1.0000000000000001e-10 in double, above the 1e-10 the PDKs' cards give at that bound: it is written
# 1e-10 (EOTACC only enters with CAPMOD != 0).
if [ -n "${BSIMCMG107_DIR:-}" ]; then
  mkdir "$tmp/cmg107"
  cp "$BSIMCMG107_DIR"/*.va "$BSIMCMG107_DIR"/*.include "$tmp/cmg107/"
  perl -pi -e 's/\r\n/\n/g; s/^(parameter real EOTACC\s*=\s*EOT from )\[0\.1n:inf\)/$1\[1e-10:inf)/ and $n++; END { $n or die "bsimcmg 107: EOTACC bound patch no longer applies\n" }' \
    "$tmp/cmg107/bsimcmg_body.include"
  perl -0pi -e 's/\r\n/\n/g; s/^module bsimcmg\(d, g, s, e\) `attr\([^\n]*\);$/module bsimcmg(d, g, s, e);/m or die "bsimcmg 107: module patch no longer applies\n"' \
    "$tmp/cmg107/bsimcmg_main.va"
  perl -pi -e 's/\r\n/\n/g; if (/^(\s*)((?:parameter|localparam|real|integer|aliasparam)\b.*?)\s*`attr\((.*)\)\s*;(.*)$/) {
                 my ($i, $d, $a, $t) = ($1, $2, $3, $4);
                 if ((() = /`attr\(/g) == 1) { $a =~ s/"\s+(\w+\s*=)/", $1/g; $_ = "$i(* $a *) $d;$t\n" } }' \
    "$tmp/cmg107"/*.include "$tmp/cmg107"/*.va
  "$OPENVAF" "$tmp/cmg107/bsimcmg.va" -o "$out/bsimcmg107.osdi"
fi
# HICUM/L2 2.4.0, the version of ngspice's native HICUM (BJT LEVEL 8); unpatched, it matches native to 4e-5
"$OPENVAF" "$OPENVAF_DIR/integration_tests/HICUML2/hicuml2.va" -o "$out/hicum2.osdi"
# VBIC (BJT LEVEL 4, 9) as ngspice 47 runs it: generated from ngspice's own vbicload.c / vbictemp.c (tests/models/vbic_gen.py)
"$OPENVAF" "$(dirname "$0")/models/vbic_ng.va" -o "$out/vbic.osdi"
# VDMOS (.model VDMOS) as ngspice 47 runs it: a port of ngspice's vdmosload.c / vdmostemp.c (tests/models/vdmos_ng.va)
"$OPENVAF" "$(dirname "$0")/models/vdmos_ng.va" -o "$out/vdmos.osdi"
# BSIM-SOI 4.6 (ngspice's native B4SOI, LEVEL 10/58, is 4.4). bsimsoi.va adds the overlap charges to qgate
# (for the QG/CGG outputs) and then stamps ddt(qgate) from gate to body, beside its own gate-drain and gate-source
# overlap branches: the overlap capacitance counted twice and pumped into a floating body (native
# b4soild.c loads only the intrinsic charge there). Gate to body takes the intrinsic qgi:
perl -0pe 's/\r\n/\n/g; s/I\(gi,b\)\s*<\+\s*B4SOItype \* ddt\(qgate\);/I(gi,b)  <+ B4SOItype * ddt(qgi);/ or die "bsimsoi.va: qgate patch no longer applies\n"' \
  "$OPENVAF_DIR/integration_tests/BSIMSOI/bsimsoi.va" > "$tmp/bsimsoi.va"
"$OPENVAF" "$tmp/bsimsoi.va" -o "$out/bsimsoi.osdi"
# EKV 2.6 has no native ngspice model: ngspice runs it through OSDI only. ekv.va defaults TNOM to 25 C
# (ngspice: 27), and declares L, W, M, NS, AS, AD, PS and PD as model parameters, so an instance cannot give them.
perl -0pe 's/\r\n/\n/g; s/`define DEFAULT_TNOM 25\b/`define DEFAULT_TNOM 27/ or die "ekv.va: TNOM patch no longer applies\n";
           s/^(\s*)parameter real (L|W|M|NS|AS|AD|PS|PD) =/$1(* type="instance" *) parameter real $2 =/mg == 8 or die "ekv.va: instance patch no longer applies\n"' \
  "$OPENVAF_DIR/integration_tests/EKV/ekv.va" > "$tmp/ekv.va"
"$OPENVAF" "$tmp/ekv.va" -o "$out/ekv.osdi"
# IHP SG13G2's own PSP103 (module psp103va), R3_CMC resistors, MOS varactor and MOM capacitors, when its PDK
# files are in datasets/pdk/ihp (ngspice loads them at start-up there; the harness netlists name them with .osdi)
ihp="$out/../pdk/ihp/ihp-sg13g2/libs.tech/verilog-a"
for m in psp103/psp103 r3_cmc/r3_cmc mosvar/mosvar cap_cmomi/cap_cmomi cap_cmomf/cap_cmomf; do
  [ -f "$ihp/$m.va" ] && "$OPENVAF" "$ihp/$m.va" -o "$out/${m#*/}.osdi"
done
# bsim3.va (Cogenda's port of BSIM3v3.3) differs from ngspice's b3*.c in five places; the patched copy matches
# the native model at 27, -40 and 125 C (DC, AC, noise, PMOS) to 1e-3:
#  - TNOM defaults to 25 C where ngspice uses 27;
#  - XPART defaults to 1.0 for version > 3.031 where b3set.c uses 0.0 (the 40/60 charge partition);
#  - the overlap charges qgdo / qgso use the bias-dependent local_cgdo / local_cgso in place of the CGDO / CGSO
#    parameters (b3ld.c), double counting CGDL / CGSL;
#  - Leff / Weff drop XL / XW (b3temp.c: L + XL - 2 dL), and the dL power laws use the drawn L, W;
#  - the channel thermal noise (NOIMOD 1, 3) uses hand-written Gm / Gds / Gmb whose "not calculated" terms are
#    zero (it came out 0.75 x native amplitude); ddx() of Ids gives the exact derivatives.
perl -0pe 's/\r\n/\n/g; s/`define DEFAULT_TNOM 25\b/`define DEFAULT_TNOM 27/ or die "bsim3.va: TNOM patch no longer applies\n";
           s/BSIM3xpart=1\.0;/BSIM3xpart=0.0;/ or die "bsim3.va: XPART patch no longer applies\n";
           s/(qgdo = [^;]*;)/($x=$1) =~ s{local_cgdo}{BSIM3cgdo}g; $x/ge;
           s/(qgso = [^;]*;)/($x=$1) =~ s{local_cgso}{BSIM3cgso}g; $x/ge;
           s/Lnew = l;\s*Wnew = w;\s*Ldrn = Lnew-xl;\s*Wdrn = Wnew-xw;/Lnew = l + xl;\n        Wnew = w + xw;\n        Ldrn = l;\n        Wdrn = w;/ or die "bsim3.va: XL patch no longer applies\n";
           s/pow\(Lnew, (BSIM3L[lw]n|BSIM3Wln)\)/pow(Ldrn, $1)/g;
           s/pow\(Wnew, (BSIM3Lwn|BSIM3Wwn)\)/pow(Wdrn, $1)/g;
           s/dbeta_dVg = CoxWovL \* dueff_dVg.*?Gm = Gm \* dVgsteff_dVg;\s*Gmb = Gmb \* dVbseff_dVb;/Gm = BSIM3type * ddx(Ids, V(g));\n                Gds = abs(ddx(Ids, V(di)));\n                Gmb = BSIM3type * ddx(Ids, V(b));/s or die "bsim3.va: noise patch no longer applies\n";
           s/8 \* `P_K \* T \* \(Gm \+ Gds \+ Gmb\) \/ 3/8 * `P_K * T * abs(Gm + Gds + Gmb) \/ 3/ or die "bsim3.va: noise sign patch no longer applies\n"' \
  "$OPENVAF_DIR/integration_tests/BSIM3/bsim3.va" | opvars BSIM3 g b Ids qbd qbs > "$tmp/bsim3.va"
"$OPENVAF" "$tmp/bsim3.va" -o "$out/bsim3.osdi"
