#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# tests/dynamic_world.sh - smoke test of the Dynamic World tool (deep_learning 16)
#
# Runs the tool with saga_cmd on a 1024 x 1024 crop of a Sentinel-2 L1C scene
# near Minden (B2-B8, B11, B12) and compares land cover, confidence and class
# probabilities with the expected results: the land cover exactly (integer),
# confidence and probabilities within 4 significant digits or 2e-4 absolute by
# default. The test data are unpacked from models/dynamic_world.tar of the test
# data repository by ctest (tests/CMakeLists.txt).
#
# Environment:
#   SAGA_CMD     saga_cmd to use (default: saga_cmd from PATH)
#   TESTDATA     folder with the test data (models/...) (default: ~/.cache/saga-deep-learning/testdata)
#   COMPARE      options of the comparison (default: "-MODE=1 -DIGITS=4 -ABS_TOL=2e-4")
#   REPORTS      where the comparison reports of failed comparisons go
#                (default: test-reports in the current directory)

set -euo pipefail

CASE="models/dynamic_world/minden_1024x1024"
SCENE="S2C_MSIL1C_20260725T103621_N0512_R008_T32UMD_20260725T130435"

SAGA_CMD="${SAGA_CMD:-saga_cmd}"
TESTDATA="${TESTDATA:-${XDG_CACHE_HOME:-$HOME/.cache}/saga-deep-learning/testdata}"
COMPARE="${COMPARE:--MODE=1 -DIGITS=4 -ABS_TOL=2e-4}"
REPORTS="${REPORTS:-test-reports}"

DATA="$TESTDATA/$CASE"

OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

LOG="$OUT/dw.log"
LC="$OUT/dw_landcover.sg-grd-z"
CONF="$OUT/dw_confidence.sg-grd-z"
PROBA="$OUT/dw_class_probabilities.sg-gds-z"

#----------------------------------------------------------
# run
echo "running Dynamic World on $CASE"

status=0
"$SAGA_CMD" --flags=q deep_learning 16 \
	-B2="$DATA/${SCENE}_B02.tif" \
	-B3="$DATA/${SCENE}_B03.tif" \
	-B4="$DATA/${SCENE}_B04.tif" \
	-B5="$DATA/${SCENE}_B05.tif" \
	-B6="$DATA/${SCENE}_B06.tif" \
	-B7="$DATA/${SCENE}_B07.tif" \
	-B8="$DATA/${SCENE}_B08.tif" \
	-B11="$DATA/${SCENE}_B11.tif" \
	-B12="$DATA/${SCENE}_B12.tif" \
	-CLASSES="$LC" \
	-CONFIDENCE="$CONF" \
	-PROBABILITIES="$PROBA" \
	-SCALE=10000 \
	-OFFSET=-1000 \
	-TILE_SIZE=1024 \
	-MARGIN=0 \
	-BATCH_SIZE=1 \
	-DEVICE=0 \
	-RUNNER=0 \
	> "$LOG" 2>&1 || status=$?

error=""
if   [ "$status" -ne 0 ]; then error="saga_cmd exited with $status"
elif [ ! -s "$LC"    ];   then error="no land cover written"
elif [ ! -s "$CONF"  ];   then error="no confidence written"
elif [ ! -s "$PROBA" ];   then error="no class probabilities written"
fi

if [ -n "$error" ]; then
	echo "FAIL: $error"
	echo "---- saga_cmd output ----"; cat "$LOG"; echo "-------------------------"
	exit 1
fi

info="$(grep -Eo "total execution time: [0-9]+ milliseconds \([^)]*\)" "$LOG")"

#----------------------------------------------------------
# comparison with the expected results, all outputs in one report
EXPECTED_LC="$DATA/expected/landcover.sg-grd-z"
EXPECTED_CONF="$DATA/expected/confidence.sg-grd-z"
EXPECTED_PROBA="$DATA/expected/class_probabilities.sg-gds-z"

if [ ! -s "$EXPECTED_LC" ] || [ ! -s "$EXPECTED_CONF" ] || [ ! -s "$EXPECTED_PROBA" ]; then
	echo "PASS: $info; no expected results in the test data, not compared"
	exit 0
fi

COMPARED="$OUT/compare.log"
REPORT="$OUT/compare.csv"

status=0
# shellcheck disable=SC2086   # COMPARE holds several options
"$SAGA_CMD" --flags=q deep_learning 3 \
	-RESULT="$LC;$CONF;$PROBA" \
	-EXPECTED="$EXPECTED_LC;$EXPECTED_CONF;$EXPECTED_PROBA" \
	$COMPARE -REPORT_FILE="$REPORT" > "$COMPARED" 2>&1 || status=$?

if [ "$status" -ne 0 ]; then
	mkdir -p "$REPORTS"
	cp "$COMPARED" "$REPORTS/dynamic_world_compare.log"
	[ -s "$REPORT" ] && cp "$REPORT" "$REPORTS/dynamic_world_compare.csv"
	echo "FAIL: $info; differs from the expected results ($COMPARE), report: $REPORTS/dynamic_world_compare.csv"
	echo "---- comparison (summary) ----"; grep -Ev "^\s*$" "$COMPARED" | grep -E "\(float|\(integer|compared:|differ|NoData in" || cat "$COMPARED"; echo "------------------------------"
	exit 1
fi

echo "PASS: $info; $(grep -Eo "[0-9]+ identical \([0-9.]+ %\)" "$COMPARED" | head -1) ($COMPARE)"
