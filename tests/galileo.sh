#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# tests/galileo.sh - smoke test of the Galileo Embeddings tool (deep_learning 20)
#
# Downloads the 50 x 50 test crop of the Venner Moor (12 months of Sentinel-1
# and Sentinel-2) from the test data repository at a fixed revision, runs the
# tool with saga_cmd and checks that it succeeds and writes its output.
#
#   tests/galileo.sh                      nano model
#   SIZE=1 tests/galileo.sh               tiny (0 nano, 1 tiny, 2 base)
#
# Environment:
#   SAGA_CMD     saga_cmd to use (default: saga_cmd from PATH)
#   TESTDATA     where to keep the downloads (default: ~/.cache/saga-deep-learning/testdata)
#   SIZE         model size (default: 0 = nano)

set -euo pipefail

REPO="jspitzmueller/saga-deep-learning"
REVISION="82ee5324094ab794795ce3db5caa95a4f76c13a8"
CASE="models/galileo/venner-moor_50x50_2025"

SAGA_CMD="${SAGA_CMD:-saga_cmd}"
TESTDATA="${TESTDATA:-${XDG_CACHE_HOME:-$HOME/.cache}/saga-deep-learning/testdata}"
SIZE="${SIZE:-0}"

DATA="$TESTDATA/$REVISION/$CASE"
mkdir -p "$DATA"

#----------------------------------------------------------
# test data, downloaded once per revision
S2=() ; S1=()

for month in 01 02 03 04 05 06 07 08 09 10 11 12; do
	for sensor in S2 S1; do
		file="${sensor}_2025_${month}.tif"
		if [ ! -s "$DATA/$file" ]; then
			echo "downloading $file"
			curl -fsSL --retry 3 -o "$DATA/$file.part" \
				"https://huggingface.co/datasets/$REPO/resolve/$REVISION/$CASE/$file"
			mv "$DATA/$file.part" "$DATA/$file"
		fi
	done
	S2+=("$DATA/S2_2025_$month.tif")
	S1+=("$DATA/S1_2025_$month.tif")
done

join() { local IFS=";"; echo "$*"; }

#----------------------------------------------------------
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

LOG="$OUT/galileo.log"

echo "running Galileo (size $SIZE) on $CASE"

set +e
"$SAGA_CMD" deep_learning 20 \
	-S2="$(join "${S2[@]}")" \
	-S1="$(join "${S1[@]}")" \
	-EMBEDDINGS="$OUT/embeddings.sg-gds-z" \
	-SIZE="$SIZE" \
	-START_MONTH=0 \
	-GROUPS=0 \
	-PER_MONTH=0 \
	-DEVICE=0 \
	-RUNNER=0 \
	> "$LOG" 2>&1
STATUS=$?
set -e

#----------------------------------------------------------
fail() { echo "FAIL: $1"; echo "---- saga_cmd output ----"; cat "$LOG"; exit 1; }

[ "$STATUS" -eq 0 ]                         || fail "saga_cmd exited with $STATUS"
[ -s "$OUT/embeddings.sg-gds-z" ]           || fail "no output written"
grep -q "2500 cells with data" "$LOG"       || fail "expected 2500 cells with data"
grep -Eq "Galileo [a-z]+, [0-9]+ dimensions" "$LOG" || fail "model did not report its dimensions"

echo "PASS: $(grep -Eo "Galileo [a-z]+, [0-9]+ dimensions" "$LOG"), $(grep -Eo "total execution time: [0-9]+ milliseconds \([^)]*\)" "$LOG")"
