# SPDX-License-Identifier: GPL-3.0-or-later
#
# cmake -DMODEL=<model> -DSHA256=<sha256> -DURL=<repository> [-DTESTDATA=<folder>] -P testdata.cmake
#
# Provides <TESTDATA>/models/<MODEL> from <URL>/models/<MODEL>.tar. The sha256 of
# the unpacked tar is kept in <TESTDATA>/models/<MODEL>.sha256: a different one
# (new test data) unpacks the tar again, a folder without it (e.g. a clone of
# the test data repository) is used as it is.

if(NOT TESTDATA)
	if(DEFINED ENV{XDG_CACHE_HOME})
		set(TESTDATA "$ENV{XDG_CACHE_HOME}/saga-deep-learning/testdata")
	else()
		set(TESTDATA "$ENV{HOME}/.cache/saga-deep-learning/testdata")
	endif()
endif()

set(DIR    "${TESTDATA}/models/${MODEL}")
set(MARKER "${TESTDATA}/models/${MODEL}.sha256")
set(TAR    "${TESTDATA}/models/${MODEL}.tar")

if(EXISTS "${MARKER}")
	file(READ "${MARKER}" UNPACKED)
	string(STRIP "${UNPACKED}" UNPACKED)
	if(UNPACKED STREQUAL SHA256)
		message(STATUS "${MODEL}: test data up to date (${DIR})")
		return()
	endif()
	message(STATUS "${MODEL}: test data changed, unpacking again")
	file(REMOVE_RECURSE "${DIR}")
elseif(IS_DIRECTORY "${DIR}")
	message(STATUS "${MODEL}: using the test data in ${DIR} as they are (not unpacked from ${MODEL}.tar)")
	return()
endif()

message(STATUS "${MODEL}: downloading ${URL}/models/${MODEL}.tar")
file(DOWNLOAD "${URL}/models/${MODEL}.tar" "${TAR}"
	EXPECTED_HASH SHA256=${SHA256}
	STATUS STATUS
)
list(GET STATUS 0 CODE)
if(NOT CODE EQUAL 0)
	file(REMOVE "${TAR}")
	message(FATAL_ERROR "${MODEL}: download failed: ${STATUS}")
endif()

file(ARCHIVE_EXTRACT INPUT "${TAR}" DESTINATION "${TESTDATA}/models")
file(REMOVE "${TAR}")

if(NOT IS_DIRECTORY "${DIR}")
	message(FATAL_ERROR "${MODEL}: ${MODEL}.tar has no folder ${MODEL}/")
endif()

file(WRITE "${MARKER}" "${SHA256}\n")
message(STATUS "${MODEL}: test data unpacked to ${DIR}")
