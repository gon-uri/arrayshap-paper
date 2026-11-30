#!/bin/bash
# Download the raw result files of the experiments (release v1.0 of this repository) and unpack each
# archive into the folders where the scripts expect it (experiments/results/ and experiments/rev/<item>/).
#
#   bash scripts/fetch_raw_results.sh            all archives
#   bash scripts/fetch_raw_results.sh G_noise    one experiment (e2, e3 or a folder name of experiments/rev/)
#
# Each archive is a .tar.gz of one experiment's raw per-unit result files and the tables collected from
# them, with paths relative to the repository root; files already in the repository are not in the
# archives. The SHA-256 of each archive is checked before it is unpacked.
#
# Download: with the GitHub CLI (gh) when it is installed and logged in, otherwise with curl.
set -euo pipefail

REPO="gon-uri/arrayshap-paper"
TAG="v1.0"
BASE="https://github.com/${REPO}/releases/download/${TAG}"

# name of the archive : SHA-256
ARCHIVES=(
  "e2.tar.gz:345c3e5aee053e138fe4b2bea38981eb8ade438f7ca481595ea3dd261ca1f23b"
  "e3.tar.gz:edb472f875e5eb9e4703656948929bd9708bab143ab4906a46f3f7ce87d1f19b"
  "A_design_weights.tar.gz:531fd2476d8aaa8553dc0ac7baa29a9ed020653b81006d36d07fb1260fb5e247"
  "B_spectrum.tar.gz:ed062ecf6f233075263681610026de82cd7d8718c93c9e4be2cf2a3af7e73b63"
  "C_kernel_large.tar.gz:268dffe8f85f91c4a301132bee878768e4d1c5b2ae9c3bcd9499c9e039aaf68c"
  "D0_kernelshap.tar.gz:ee364f960a6d1f86e82a2a041a6fd8bc351ceefd45c9585548ca7d27225adaa0"
  "D_baselines_large.tar.gz:ed1f9eb029f8eb30a5fe09f49bddae2e5847957e2d7e53cb306808ce829ffb3f"
  "E_ffd_adaptive.tar.gz:5e37c2c36760ff3db62b7c53e782e3a05274f437eee50e9155de24e86f761ef0"
  "F_media.tar.gz:0a427e45ca8c91b136bc17964c5cf86582e53c59af60d03c2dd6395fa67df4d8"
  "G_noise.tar.gz:835012eeffd2cab006bf43e785cbfce159c72455507e487b916596e49bd057e8"
  "I_gp.tar.gz:98525e079af01b481f80d04c25f20879eeac70597442818b7fd3ab1da88facef"
  "J_controlled_games.tar.gz:0c107f6624d7389518d5383d3fffacc5ca8aaa6e21cb105bd669716b53ef75d9"
  "K_target_and_cost.tar.gz:85f160ddc78ae2d128b9c7fe26f167eb93047f6de21ce1fedfd42841a7f4f8d3"
  "P_pairs_tabular.tar.gz:54e0b5c99285b8bfee9e6671e5e8590491997f0a60aed2d139323101236a7309"
  "R_shift.tar.gz:52ef970176996e0d471a5f029dcf3b6359eb09ad4c4b6d620382b802dae41f4a"
  "S2_array_sensitivity.tar.gz:41c8ad7e7421df0859efc7f3dc7edd3d56c164ca74f8fb8e8fc414b8392321d1"
  "W_warning.tar.gz:6f6de6b9f7db58fbb2642ef94cf0e10f3c187a11540fb18158c0036e5591b105"
  "Y_fresh_media.tar.gz:44227e93b57dae5d8b841134bb8d4edb09cff3fea3f754a1505ff26d8e5cc9b6"
)

if [ $# -gt 0 ]; then
  found=0
  for entry in "${ARCHIVES[@]}"; do
    [ "${entry%%.tar.gz:*}" = "$1" ] && found=1
  done
  [ "$found" = 1 ] || { echo "unknown experiment: $1" >&2; exit 2; }
fi

if command -v sha256sum >/dev/null 2>&1; then
  SHA="sha256sum"
else
  SHA="shasum -a 256"
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
for entry in "${ARCHIVES[@]}"; do
  name="${entry%%:*}"; sha="${entry#*:}"
  if [ $# -gt 0 ] && [ "${name%.tar.gz}" != "$1" ]; then continue; fi
  echo "== $name"
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    gh release download "$TAG" --repo "$REPO" --pattern "$name" --dir "$TMP"
  else
    curl -fL --retry 3 -o "$TMP/$name" "$BASE/$name"
  fi
  echo "$sha  $TMP/$name" | $SHA -c -
  tar -xzf "$TMP/$name" -C "$ROOT"
  rm -f "$TMP/$name"
done
