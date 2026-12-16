#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# tests/download.sh - downloads the test data listed in tests/testdata.json
# and checks the sha256 of each file.
#
#   tests/download.sh                                   all files
#   tests/download.sh models/galileo/                   only files below this path
#
# A file that is already there with the right checksum is not downloaded again,
# a file with a different checksum is (the test data changed). A file without
# checksum in the list is downloaded and its checksum printed, to be added to
# the list. "revision" is "main" or a commit of the test data repository.
#
# Environment:
#   TESTDATA     where to keep the downloads (default: ~/.cache/saga-deep-learning/testdata)

set -euo pipefail

LIST="$(dirname "$0")/testdata.json"
TESTDATA="${TESTDATA:-${XDG_CACHE_HOME:-$HOME/.cache}/saga-deep-learning/testdata}"
PREFIX="${1:-}"

BASE=$(jq -r '"https://huggingface.co/datasets/\(.repo)/resolve/\(.revision)"' "$LIST")

sha() { sha256sum "$1" | cut -d " " -f 1; }

failed=0

while read -r path hash; do
	dest="$TESTDATA/$path"

	if [ -s "$dest" ] && [ -n "$hash" ] && [ "$(sha "$dest")" = "$hash" ]; then
		continue   # there and unchanged
	fi

	if [ ! -s "$dest" ] || [ -n "$hash" ]; then
		echo "downloading $path"
		mkdir -p "$(dirname "$dest")"
		curl -fsSL --retry 3 -o "$dest.part" "$BASE/$path"
		mv "$dest.part" "$dest"
	fi

	actual="$(sha "$dest")"

	if [ -z "$hash" ]; then
		echo "no checksum in testdata.json for $path, it is: $actual"
	elif [ "$actual" != "$hash" ]; then
		echo "checksum mismatch: $path"
		echo "  testdata.json: $hash"
		echo "  downloaded   : $actual"
		rm -f "$dest"
		failed=1
	fi
done < <(jq -r --arg p "$PREFIX" '.files | to_entries[] | select(.key | startswith($p)) | "\(.key) \(.value)"' "$LIST")

exit "$failed"
