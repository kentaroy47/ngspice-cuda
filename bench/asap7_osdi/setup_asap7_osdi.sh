#!/usr/bin/env bash
# Zero-sudo, SHA-256-verified setup of OpenVAF-Reloaded + BSIM-CMG 107.0 OSDI
# + open-source ASAP7 r1p7 (7nm predictive FinFET, BSD-3-Clause) model cards
# for ngspice-cuda (requires ngspice built with --enable-osdi).
#
# Usage:
#   ./setup_asap7_osdi.sh [DEST_DIR]
#   (defaults to <script_dir>/asap7_env)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST_DIR="${1:-$SCRIPT_DIR/asap7_env}"

OPENVAF_VERSION="v24.0.2mob"
OPENVAF_URL_BASE="https://github.com/OpenVAF/OpenVAF-Reloaded/releases/download/${OPENVAF_VERSION}"
OPENVAF_SHA256_LINUX_X86_64="b12b7b1726d103e18c2588c3a1f91f8475cf03df8a3bde14d919797d221e3110"

BSIMCMG_URL_BASE="https://raw.githubusercontent.com/CedarEDA/CMC.jl/548cc7aec3fabcc6765b38eaa8ecef1b2630607a/cmc_models/bsimcmg107"
ASAP7_COMMIT="58d72c9d291e186a77468586ab0c43d8a21eda6a"
ASAP7_RAW_BASE="https://raw.githubusercontent.com/The-OpenROAD-Project/asap7_pdk_r1p7/${ASAP7_COMMIT}/models/hspice"

mkdir -p "$DEST_DIR/openvaf" "$DEST_DIR/bsimcmg107/src" "$DEST_DIR/bsimcmg107/osdi-src" "$DEST_DIR/models"

fetch_verified() {
  local url="$1" expected="$2" dst="$3"
  if [ -f "$dst" ]; then
    local got
    got="$(sha256sum "$dst" | awk '{print $1}')"
    if [ "$got" = "$expected" ]; then
      return 0
    fi
  fi
  curl -fsSL "$url" -o "$dst"
  local got
  got="$(sha256sum "$dst" | awk '{print $1}')"
  if [ -n "$expected" ] && [ "$got" != "$expected" ]; then
    echo "ERROR: SHA-256 mismatch for $dst (got $got, expected $expected)" >&2
    rm -f "$dst"
    exit 1
  fi
}

echo "=== [1/3] Fetching OpenVAF-Reloaded (${OPENVAF_VERSION}, Linux x86_64) ==="
OPENVAF_BIN="$DEST_DIR/openvaf/bin/openvaf-r"
if [ ! -x "$OPENVAF_BIN" ]; then
  if [ "$(uname -s)" != "Linux" ] || [ "$(uname -m)" != "x86_64" ]; then
    echo "ERROR: Prebuilt OpenVAF fetch supports Linux x86_64. Please install openvaf-r manually and set OPENVAF_BIN." >&2
    exit 1
  fi
  TGZ="$DEST_DIR/openvaf-r-${OPENVAF_VERSION}-linux-x86_64.tar.gz"
  fetch_verified "${OPENVAF_URL_BASE}/openvaf-r-${OPENVAF_VERSION}-linux-x86_64.tar.gz" "$OPENVAF_SHA256_LINUX_X86_64" "$TGZ"
  tar -xzf "$TGZ" -C "$DEST_DIR/openvaf" --strip-components=1
fi
"$OPENVAF_BIN" --version

echo "=== [2/3] Fetching & compiling BSIM-CMG 107.0.0 Verilog-A -> bsimcmg107.osdi ==="
OSDI_OUT="$DEST_DIR/bsimcmg107/bsimcmg107.osdi"
if [ ! -f "$OSDI_OUT" ]; then
  while read -r sum fname; do
    [ -z "$fname" ] && continue
    fetch_verified "${BSIMCMG_URL_BASE}/${fname}" "$sum" "$DEST_DIR/bsimcmg107/src/${fname}"
  done << 'EOF'
0c675985267a42f6e0568c7884ef3144380cc44b981b70666fcdab3cf899fc86  bsimcmg.va
a44583619647d011ca210cfd90bd0c09989af8234ffd71b14d5a5977fc3e2f23  bsimcmg_main.va
a72e6e86287047aed791a2b0c971a4bf5485d05aaa88fedd150bb9c1ff790464  bsimcmg_body.include
f38270b9871735436a23e2f35c895475a123fed3447d282193f7de7c7037f502  bsimcmg_binning_parameters.include
7914e59990fb42d396c41c54a6b1a79b2ecc9abd6619ca05d9444f3265a983c7  bsimcmg_cfringe.include
29b63e4123af1261efa846428270cc13c0902ce394b799eea0defcb43a065700  bsimcmg_compute_nqsmod3_segment.include
4d579bece66018886991744e899b3d911397ca3ce75c1a33348a228e86bb2d3e  bsimcmg_load_nqsmod3_segments.include
9c659e7bdb3b6599841df9b9f842dca1358a4c0aa484305085b551af480577b1  bsimcmg_nqsmod3.va
9a64465c5e80404bb7aca54ff3d85bfa3d5a573303ba758317ad217f29cd7293  bsimcmg_nqsmod3_iv_cv.include
000639b0a46c8c1d4e53d6d6aa53fb3e201357cadf647a7df3464559ee9ea89c  bsimcmg_quasi_static_cv.include
f657a19fea0da38be51adaeb2bdd16ca9807d44a06460d7935a58301b63f720f  bsimcmg_rdsmod.include
dfe1b8923b01e0040d85c9deaf66c82de9df9f47e93d8526df50f206da9fab69  common_defs.include
EOF

  cp "$DEST_DIR/bsimcmg107/src/"*.va "$DEST_DIR/bsimcmg107/src/"*.include "$DEST_DIR/bsimcmg107/osdi-src/"

  # Expose BSIM-CMG 107 per-instance parameters (L, NFIN, NF, ...) in OSDI
  SED_SCRIPT="$DEST_DIR/bsimcmg107/osdi-src/.prepare.sed"
  : > "$SED_SCRIPT"
  for p in L D TFIN FPITCH NF NFIN NGCON ASEO ADEO PSEO PDEO ASEJ ADEJ PSEJ PDEJ \
           COVS COVD CGSP CGDP CDSP NRS NRD LRSD DTEMP DELVTRAND U0MULT; do
    printf 's/^([[:space:]]*)parameter (real|integer)([[:space:]]+)%s([[:space:]]*=)/\\1(*type="instance"*) parameter \\2\\3%s\\4/\n' "$p" "$p" >> "$SED_SCRIPT"
  done
  sed -E -f "$SED_SCRIPT" "$DEST_DIR/bsimcmg107/src/bsimcmg_body.include" > "$DEST_DIR/bsimcmg107/osdi-src/bsimcmg_body.include.tmp"
  rm -f "$SED_SCRIPT"
  # Fix 1-ULP EOTACC lower-bound rounding (0.1n vs 1e-10 in ASAP7 cards)
  sed 's/^parameter real EOTACC    =  EOT from \[0\.1n:inf);/parameter real EOTACC    =  EOT from [1e-10:inf);/' \
    "$DEST_DIR/bsimcmg107/osdi-src/bsimcmg_body.include.tmp" > "$DEST_DIR/bsimcmg107/osdi-src/bsimcmg_body.include"
  rm -f "$DEST_DIR/bsimcmg107/osdi-src/bsimcmg_body.include.tmp"

  (cd "$DEST_DIR/bsimcmg107/osdi-src" && "$OPENVAF_BIN" --target_cpu generic -o "$OSDI_OUT" bsimcmg.va)
fi
ls -lh "$OSDI_OUT"

echo "=== [3/3] Fetching & adapting ASAP7 r1p7 model cards (TT/FF/SS) ==="
for corner in TT FF SS; do
  RAW_PM="$DEST_DIR/models/7nm_${corner}_raw.pm"
  ADAPT_PM="$DEST_DIR/models/7nm_${corner}.pm"
  if [ ! -f "$ADAPT_PM" ]; then
    curl -fsSL "${ASAP7_RAW_BASE}/7nm_${corner}_160803.pm" -o "$RAW_PM"
    sed -E \
      -e 's/^\.model ([a-z_]+) nmos level = 72 *$/\.model \1 bsimcmg devtype=1/' \
      -e 's/^\.model ([a-z_]+) pmos level = 72 *$/\.model \1 bsimcmg devtype=0/' \
      "$RAW_PM" > "$ADAPT_PM"
    n_mod="$(grep -c '^\.model [a-z_]* bsimcmg devtype=[01]$' "$ADAPT_PM")"
    if [ "$n_mod" != "8" ]; then
      echo "ERROR: Expected 8 BSIM-CMG models in $ADAPT_PM, got $n_mod" >&2
      exit 1
    fi
  fi
done

cat > "$DEST_DIR/models/asap7_osdi.lib" << EOF
* ASAP7 r1p7 (7nm predictive FinFET) process corners for ngspice OSDI (BSIM-CMG 107.0)
* Upstream ASAP7 r1p7 license: BSD-3-Clause (Arizona State University / OpenROAD)
.lib tt
.include "$DEST_DIR/models/7nm_TT.pm"
.endl tt

.lib ff
.include "$DEST_DIR/models/7nm_FF.pm"
.endl ff

.lib ss
.include "$DEST_DIR/models/7nm_SS.pm"
.endl ss
EOF

echo ""
echo "ASAP7 7nm OSDI setup complete:"
echo "  OSDI : $OSDI_OUT"
echo "  LIB  : $DEST_DIR/models/asap7_osdi.lib"
