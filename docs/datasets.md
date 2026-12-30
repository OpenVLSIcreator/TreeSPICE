# Reference datasets (not in the repository)

Some regression harnesses need external data kept out of git under `datasets/` (git-ignored). Each harness — and the
OSDI-backed checks in `test_engine_fixes` — skips cleanly when its data is absent.

| Path | Used by | Source |
|---|---|---|
| `datasets/ibmpg/ibmpgN.{spice,solution}.bz2` | `tests/ibmpg_diff.py` | IBM power-grid benchmarks (public) |
| `datasets/xyce/` | `tests/xyce_diff.py` | Gold regression subset from the Xyce test suite |
| `datasets/pdk/{ihp,sky130}` | `tests/char_cells.py`, `tests/ngspice_diff` | Open PDK model files (sparse download) |
| `datasets/osdi/*.osdi` | `tests/ngspice_diff`, `tests/test_engine_fixes.cpp` | Built by `tests/build_osdi.sh` |

## Building the OSDI compact models

Download a release binary of [OpenVAF-Reloaded](https://github.com/OpenVAF/OpenVAF-Reloaded) and sparse-clone the
reference `.va` models (plus Xyce's BSIM-CMG 107.0.0 if you want `bsimcmg107.osdi`):

```bash
git clone --filter=blob:none --no-checkout https://github.com/arpadbuermen/OpenVAF.git /tmp/openvaf-src
git -C /tmp/openvaf-src sparse-checkout set integration_tests
git -C /tmp/openvaf-src checkout

# Optional: BSIM-CMG 107.0.0 (ASAP7/ASAP5 FinFET LEVEL=72 VERSION=107)
git clone --filter=blob:none --no-checkout https://github.com/Xyce/Xyce.git /tmp/xyce-src
git -C /tmp/xyce-src sparse-checkout set utils/ADMS/examples/bsimcmg_107.0.0/code
git -C /tmp/xyce-src checkout

OPENVAF=/path/to/openvaf-r \
OPENVAF_DIR=/tmp/openvaf-src \
BSIMCMG107_DIR=/tmp/xyce-src/utils/ADMS/examples/bsimcmg_107.0.0/code \
tests/build_osdi.sh
```

Rebuild `datasets/osdi` whenever `tests/build_osdi.sh` changes, or point `TREESPICE_OSDI_PATH` at an existing
directory of compiled `.osdi` files.
