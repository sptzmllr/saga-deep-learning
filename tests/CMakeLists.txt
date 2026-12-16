# SPDX-License-Identifier: GPL-3.0-or-later
#
# Smoke tests, enabled with -DDL_TESTS=ON:
#
#   ctest --test-dir build                      all tests
#   ctest --test-dir build -R omnicloudmask     only these
#   ctest --test-dir build -LE slow             without the slow ones
#
# Test data: one tar per model in the test data repository (models/<model>.tar),
# checked by its sha256 below and unpacked to <DL_TESTDATA>/models/<model>. A
# model folder that is there without having been unpacked by the tests (e.g. a
# clone of the test data repository) is used as it is.
#
# saga_cmd has to find the built library, e.g. installed to SAGA's tool folder.

set(DL_TESTDATA     "" CACHE PATH     "Test data (folder with models/), empty: ~/.cache/saga-deep-learning/testdata at test time")
set(DL_TESTDATA_URL "https://huggingface.co/datasets/jspitzmueller/saga-deep-learning/resolve/main" CACHE STRING "Test data repository, 'main' or a revision")
set(DL_SAGA_CMD     "saga_cmd" CACHE STRING   "saga_cmd used by the tests")
set(DL_COMPARE      "-MODE=1 -DIGITS=4 -ABS_TOL=2e-4" CACHE STRING "Options of the comparison with the expected results (Compare Results tool)")

mark_as_advanced(DL_TESTDATA_URL)

# environment of all tests, empty values are left to the scripts' defaults
set(DL_TEST_ENV
	"SAGA_CMD=${DL_SAGA_CMD}"
	"COMPARE=${DL_COMPARE}"
	"REPORTS=${CMAKE_BINARY_DIR}/test-reports"
)

if(DL_TESTDATA)
	list(APPEND DL_TEST_ENV "TESTDATA=${DL_TESTDATA}")
endif()

#________________________________________
# dl_testdata(<model> <sha256>): fixture that provides models/<model>
function(dl_testdata MODEL SHA256)
	add_test(NAME testdata_${MODEL}
		COMMAND ${CMAKE_COMMAND}
			-DMODEL=${MODEL} -DSHA256=${SHA256}
			-DURL=${DL_TESTDATA_URL} -DTESTDATA=${DL_TESTDATA}
			-P ${CMAKE_CURRENT_SOURCE_DIR}/testdata.cmake
	)
	set_tests_properties(testdata_${MODEL} PROPERTIES FIXTURES_SETUP testdata_${MODEL} LABELS testdata)
endfunction()

# dl_test(<name> <model> <script> [LABELS ...] [ENV ...])
function(dl_test NAME MODEL SCRIPT)
	cmake_parse_arguments(ARG "" "" "LABELS;ENV" ${ARGN})

	add_test(NAME ${NAME} COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/${SCRIPT})
	set_tests_properties(${NAME} PROPERTIES
		FIXTURES_REQUIRED testdata_${MODEL}
		ENVIRONMENT       "${DL_TEST_ENV};${ARG_ENV}"
		LABELS            "${MODEL};${ARG_LABELS}"
		TIMEOUT           1800
	)
endfunction()

#________________________________________
dl_testdata(galileo       02e48e89a38953206dadbfd48171b58a52e2a2d5eb51c09e9594cdf43aa6094f)
dl_testdata(omnicloudmask 03ae882e66af6e84f86da9f5eb646a2bca919ddf2b890a26a48351a49604395a)
dl_testdata(dynamic_world 740179706cfbd38a52b3503d7d8585a4b2c81568aeaf069fb8e2449a2a2e8ca3)

dl_test(galileo_nano galileo galileo.sh ENV SIZES=0)
dl_test(galileo_tiny galileo galileo.sh ENV SIZES=1)
dl_test(galileo_base galileo galileo.sh ENV SIZES=2 LABELS slow)

foreach(VERSION 1 2 3 4)
	dl_test(omnicloudmask_${VERSION}-0 omnicloudmask omnicloudmask.sh ENV VERSIONS=${VERSION})
endforeach()

dl_test(dynamic_world dynamic_world dynamic_world.sh)
