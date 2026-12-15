#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# tests/galileo.sh - smoke test of the Galileo Embeddings tool (deep_learning 20)
#
# Downloads the 50 x 50 test crop of the Venner Moor (12 months of Sentinel-1
# and Sentinel-2) from the test data repository at a fixed revision, runs the
# tool with saga_cmd for each model size and checks that it succeeds and
# writes its output.
#
#   tests/galileo.sh                      nano, tiny and base
#   SIZES="0 1" tests/galileo.sh          only nano and tiny (0 nano, 1 tiny, 2 base)
#
# Environment:
#   SAGA_CMD     saga_cmd to use (default: saga_cmd from PATH)
#   TESTDATA     where to keep the downloads (default: ~/.cache/saga-deep-learning/testdata)
#   SIZES        model sizes to test (default: "0 1 2")

set -euo pipefail

REPO="jspitzmueller/saga-deep-learning"
REVISION="82ee5324094ab794795ce3db5caa95a4f76c13a8"
CASE="models/galileo/venner-moor_50x50_2025"

SAGA_CMD="${SAGA_CMD:-saga_cmd}"
TESTDATA="${TESTDATA:-${XDG_CACHE_HOME:-$HOME/.cache}/saga-deep-learning/testdata}"
SIZES="${SIZES:-0 1 2}"

NAMES=(nano tiny base)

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

OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

#----------------------------------------------------------
# one run per model size: 0 = passed, 1 = failed (output printed)
run() {
	local size="$1" name="${NAMES[$1]}"
	local log="$OUT/galileo_$name.log" out="$OUT/embeddings_$name.sg-gds-z"

	echo "running Galileo $name on $CASE"

	local status=0
	"$SAGA_CMD" deep_learning 20 \
		-S2="$(join "${S2[@]}")" \
		-S1="$(join "${S1[@]}")" \
		-EMBEDDINGS="$out" \
		-SIZE="$size" \
		-START_MONTH=0 \
		-GROUPS=0 \
		-PER_MONTH=0 \
		-DEVICE=0 \
		-RUNNER=0 \
		> "$log" 2>&1 || status=$?

	local error=""
	if   [ "$status" -ne 0 ];                                  then error="saga_cmd exited with $status"
	elif [ ! -s "$out" ];                                      then error="no output written"
	elif ! grep -q "2500 cells with data" "$log";              then error="expected 2500 cells with data"
	elif ! grep -Eq "Galileo $name, [0-9]+ dimensions" "$log"; then error="model did not report its dimensions"
	fi

	if [ -n "$error" ]; then
		echo "FAIL ($name): $error"
		echo "---- saga_cmd output ----"; cat "$log"; echo "-------------------------"
		return 1
	fi

	echo "PASS ($name): $(grep -Eo "Galileo $name, [0-9]+ dimensions" "$log"), $(grep -Eo "total execution time: [0-9]+ milliseconds \([^)]*\)" "$log")"
}

#----------------------------------------------------------
failed=()

for size in $SIZES; do
	run "$size" || failed+=("${NAMES[$size]}")
done

if [ "${#failed[@]}" -gt 0 ]; then
	echo "FAILED: ${failed[*]}"
	exit 1
fi

echo "all sizes passed: $(for s in $SIZES; do printf '%s ' "${NAMES[$s]}"; done)"
