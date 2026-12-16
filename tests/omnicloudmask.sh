#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# tests/omnicloudmask.sh - smoke test of the OmniCloudMask tool (deep_learning 11)
#
# Downloads a 1000 x 1000 crop of a Sentinel-2 L1C scene near Oldenburg (B03,
# B04, B08) with tests/download.sh (files and checksums: tests/testdata.json),
# runs the tool with saga_cmd for each model version and compares cloud mask
# and class probabilities with the expected results of the test data: the mask
# exactly (integer), the probabilities within 4 significant digits or 1e-4
# absolute by default.
#
#   tests/omnicloudmask.sh                    model versions 1.0 to 4.0
#   VERSIONS="4" tests/omnicloudmask.sh       only 4.0 (choice index: 1 = 1.0 ... 4 = 4.0)
#
# Environment:
#   SAGA_CMD     saga_cmd to use (default: saga_cmd from PATH)
#   TESTDATA     where to keep the downloads (default: ~/.cache/saga-deep-learning/testdata)
#   VERSIONS     model versions to test as choice indices (default: "1 2 3 4")
#   COMPARE      options of the comparison (default: "-MODE=1 -DIGITS=4 -ABS_TOL=1e-4")
#   REPORTS      where the comparison reports of failed comparisons go
#                (default: test-reports in the current directory)

set -euo pipefail

CASE="models/omnicloudmask/oldenburg_1000x1000"
SCENE="S2C_MSIL1C_20260725T103621_N0512_R008_T32UMD_20260725T130435"

SAGA_CMD="${SAGA_CMD:-saga_cmd}"
TESTDATA="${TESTDATA:-${XDG_CACHE_HOME:-$HOME/.cache}/saga-deep-learning/testdata}"
VERSIONS="${VERSIONS:-1 2 3 4}"
COMPARE="${COMPARE:--MODE=1 -DIGITS=4 -ABS_TOL=1e-4}"
REPORTS="${REPORTS:-test-reports}"

DATA="$TESTDATA/$CASE"

#----------------------------------------------------------
# test data
TESTDATA="$TESTDATA" "$(dirname "$0")/download.sh" "$CASE/"

OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

#----------------------------------------------------------
# one run per model version: 0 = passed, 1 = failed (output printed)
run() {
	local version="$1" name="$1-0"   # choice index 1 is model version 1.0, file names use 1-0
	local log="$OUT/ocm_$name.log" mask="$OUT/ocm_${name}_mask.sg-grd-z" proba="$OUT/ocm_${name}_class_proba.sg-gds-z"

	echo "running OmniCloudMask $version.0 on $CASE"

	local status=0
	"$SAGA_CMD" --flags=q deep_learning 11 \
		-RED="$DATA/${SCENE}_B04.tif" \
		-GREEN="$DATA/${SCENE}_B03.tif" \
		-NIR="$DATA/${SCENE}_B08.tif" \
		-CLASSES="$mask" \
		-PROBABILITIES="$proba" \
		-VERSION="$version" \
		-DEVICE=0 \
		-RUNNER=0 \
		> "$log" 2>&1 || status=$?

	local error=""
	if   [ "$status" -ne 0 ]; then error="saga_cmd exited with $status"
	elif [ ! -s "$mask"  ];   then error="no cloud mask written"
	elif [ ! -s "$proba" ];   then error="no class probabilities written"
	fi

	if [ -n "$error" ]; then
		echo "FAIL ($name): $error"
		echo "---- saga_cmd output ----"; cat "$log"; echo "-------------------------"
		return 1
	fi

	local info
	info="$(grep -Eo "total execution time: [0-9]+ milliseconds \([^)]*\)" "$log")"

	#------------------------------------------------------
	# comparison with the expected results, mask and probabilities in one report
	local expected_mask="$DATA/${SCENE}_ocm_${name}_mask.sg-grd-z"
	local expected_proba="$DATA/${SCENE}_ocm_${name}_class_proba.sg-gds-z"

	if [ ! -s "$expected_mask" ] || [ ! -s "$expected_proba" ]; then
		echo "PASS ($name): $info; no expected results in the test data, not compared"
		return 0
	fi

	local compared="$OUT/compare_$name.log" report="$OUT/compare_$name.csv" status_compare=0

	# shellcheck disable=SC2086   # COMPARE holds several options
	"$SAGA_CMD" --flags=q deep_learning 3 \
		-RESULT="$mask;$proba" \
		-EXPECTED="$expected_mask;$expected_proba" \
		$COMPARE -REPORT_FILE="$report" > "$compared" 2>&1 || status_compare=$?

	if [ "$status_compare" -ne 0 ]; then
		mkdir -p "$REPORTS"
		cp "$compared" "$REPORTS/omnicloudmask_${name}_compare.log"
		[ -s "$report" ] && cp "$report" "$REPORTS/omnicloudmask_${name}_compare.csv"
		echo "FAIL ($name): $info; differs from the expected results ($COMPARE), report: $REPORTS/omnicloudmask_${name}_compare.csv"
		echo "---- comparison (summary) ----"; grep -Ev "^\s*$" "$compared" | grep -E "\(float|\(integer|compared:|differ|NoData in" || cat "$compared"; echo "------------------------------"
		return 1
	fi

	echo "PASS ($name): $info; $(grep -Eo "[0-9]+ identical \([0-9.]+ %\)" "$compared" | head -1) ($COMPARE)"
}

#----------------------------------------------------------
failed=()

for version in $VERSIONS; do
	run "$version" || failed+=("$version-0")
done

if [ "${#failed[@]}" -gt 0 ]; then
	echo "FAILED: ${failed[*]}"
	exit 1
fi

echo "all model versions passed: $VERSIONS"
