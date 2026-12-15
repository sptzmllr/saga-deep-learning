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
# If the test data has expected results (expected/embeddings_<size>.sg-gds-z),
# the outputs are compared with them by the Compare Results tool (deep_learning 3),
# within 4 significant digits or 1e-4 absolute by default.
#
# Environment:
#   SAGA_CMD     saga_cmd to use (default: saga_cmd from PATH)
#   TESTDATA     where to keep the downloads (default: ~/.cache/saga-deep-learning/testdata)
#   SIZES        model sizes to test (default: "0 1 2")
#   COMPARE      options of the comparison (default: "-MODE=1 -DIGITS=4 -ABS_TOL=1e-4",
#                from the first runs on GitHub against expected results made on
#                another machine: max. abs. differences nano 2.8e-6, tiny 1.0e-4,
#                base 3.6e-5), e.g. "-MODE=0" for bit identical
#   EXPECTED_OUT keep the outputs there, named and arranged for the test data
#                repository (to create or renew the expected results)
#   REPORTS      where the comparison reports of failed comparisons go
#                (default: test-reports in the current directory)

set -euo pipefail

REPO="jspitzmueller/saga-deep-learning"
REVISION="6193c96a17f14ac639fca739c1f7fa8d5b258174"
CASE="models/galileo/venner-moor_50x50_2025"

SAGA_CMD="${SAGA_CMD:-saga_cmd}"
TESTDATA="${TESTDATA:-${XDG_CACHE_HOME:-$HOME/.cache}/saga-deep-learning/testdata}"
SIZES="${SIZES:-0 1 2}"
COMPARE="${COMPARE:--MODE=1 -DIGITS=4 -ABS_TOL=1e-4}"
EXPECTED_OUT="${EXPECTED_OUT:-}"
REPORTS="${REPORTS:-test-reports}"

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
	"$SAGA_CMD" --flags=q deep_learning 20 \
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

	local info
	info="$(grep -Eo "Galileo $name, [0-9]+ dimensions" "$log"), $(grep -Eo "total execution time: [0-9]+ milliseconds \([^)]*\)" "$log")"

	if [ -n "$EXPECTED_OUT" ]; then
		mkdir -p "$EXPECTED_OUT/$CASE/expected"
		cp "$out" "$EXPECTED_OUT/$CASE/expected/embeddings_$name.sg-gds-z"
	fi

	#------------------------------------------------------
	# comparison with the expected result, if the test data has one
	local expected="$DATA/expected/embeddings_$name.sg-gds-z"

	if [ ! -s "$expected" ]; then
		mkdir -p "$DATA/expected"
		curl -fsSL --retry 3 -o "$expected.part" \
			"https://huggingface.co/datasets/$REPO/resolve/$REVISION/$CASE/expected/embeddings_$name.sg-gds-z" 2>/dev/null \
			&& mv "$expected.part" "$expected" || rm -f "$expected.part"
	fi

	if [ ! -s "$expected" ]; then
		echo "PASS ($name): $info; no expected result in the test data, not compared"
		return 0
	fi

	local compared="$OUT/compare_$name.log" status_compare=0

	# shellcheck disable=SC2086   # COMPARE holds several options
	"$SAGA_CMD" --flags=q deep_learning 3 -RESULT="$out" -EXPECTED="$expected" $COMPARE \
		-REPORT_FILE="$OUT/compare_$name.csv" > "$compared" 2>&1 || status_compare=$?

	if [ "$status_compare" -ne 0 ]; then
		mkdir -p "$REPORTS"
		cp "$compared" "$REPORTS/galileo_${name}_compare.log"
		[ -s "$OUT/compare_$name.csv" ] && cp "$OUT/compare_$name.csv" "$REPORTS/galileo_${name}_compare.csv"
		echo "FAIL ($name): $info; differs from the expected result ($COMPARE), report: $REPORTS/galileo_${name}_compare.csv"
		echo "---- comparison (summary) ----"; grep -Ev "^\s*$" "$compared" | grep -E "\(float|\(integer|compared:|differ" || cat "$compared"; echo "------------------------------"
		return 1
	fi

	echo "PASS ($name): $info; $(grep -Eo "[0-9]+ identical \([0-9.]+ %\)" "$compared" | head -1) ($COMPARE)"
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
