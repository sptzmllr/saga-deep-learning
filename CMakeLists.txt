# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 J. Spitzmueller

cmake_minimum_required(VERSION 3.21)	# string(JSON) 3.19, file(COPY_FILE) 3.21

#________________________________________
project(deep_learning
	VERSION      0.1.0
	DESCRIPTION  "Pretrained deep learning models for remote sensing as SAGA GIS tools"
	HOMEPAGE_URL "https://github.com/sptzmllr/saga-deep-learning"
	LANGUAGES    C CXX
)

set(TOP_PROJECT ${PROJECT_NAME})

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)	# compile_commands.json for clangd

include(GNUInstallDirs)	# definiert CMAKE_INSTALL_LIBDIR

#________________________________________
# Set a default build type for single-configuration cmake generators if no build type is set.
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
	message(STATUS "Set default build type to Release")
	set(CMAKE_BUILD_TYPE Release)
endif()

#________________________________________
if(MSVC)
	set(CMAKE_CONFIGURATION_TYPES "Debug;Release" CACHE STRING "" FORCE)

	option(PARALLEL_BUILD "Multi-processor compilation (/MP)" ON)
	if(PARALLEL_BUILD)
		add_definitions(/MP)
	endif()

	# default debug configuration to use: 'Program Database for Edit And Continue (/ZI)'
	set(CMAKE_C_FLAGS_DEBUG             "/MDd /ZI /Ob0 /Od /RTC1"       CACHE STRING "" FORCE)
	set(CMAKE_CXX_FLAGS_DEBUG           "/MDd /ZI /Ob0 /Od /RTC1"       CACHE STRING "" FORCE)
	set(CMAKE_EXE_LINKER_FLAGS_DEBUG    "/debug /INCREMENTAL /LTCG:OFF" CACHE STRING "" FORCE)
	set(CMAKE_MODULE_LINKER_FLAGS_DEBUG "/debug /INCREMENTAL /LTCG:OFF" CACHE STRING "" FORCE)
	set(CMAKE_SHARED_LINKER_FLAGS_DEBUG "/debug /INCREMENTAL /LTCG:OFF" CACHE STRING "" FORCE)
endif()

#________________________________________
# compile with OpenMP optimizations
option(OpenMP_SUPPORT "Compile with OpenMP optimizations" ON)

if(OpenMP_SUPPORT)
	message(STATUS "compile with OpenMP optimizations")
	find_package(OpenMP QUIET REQUIRED)
	set (CMAKE_C_FLAGS   "${CMAKE_C_FLAGS}   ${OpenMP_C_FLAGS}"  )
	set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

#________________________________________
# dl_embed_file(<target> <file> <symbol>)
# Embeds <file> at build time as 'const char *<symbol>',
# header: generated/<filename>_<extension>.h (e.g. resources_json.h).
# .json files are checked for validity at build time.
function(dl_embed_file TARGET FILE SYMBOL)
	get_filename_component(FILE "${FILE}" ABSOLUTE)
	get_filename_component(NAME "${FILE}" NAME)
	string(REPLACE "." "_" NAME "${NAME}")
	set(HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/${NAME}.h")

	add_custom_command(
		OUTPUT  "${HEADER}"
		COMMAND "${CMAKE_COMMAND}" -DINPUT=${FILE} -DOUTPUT=${HEADER} -DNAME=${SYMBOL}
		        -P "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
		DEPENDS "${FILE}" "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
		COMMENT "Embedding ${NAME}"
		VERBATIM
	)

	# own target per file: works even if <target> lives in another directory
	add_custom_target(${TARGET}_embed_${NAME} DEPENDS "${HEADER}")
	add_dependencies(${TARGET} ${TARGET}_embed_${NAME})
	target_include_directories(${TARGET} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
endfunction()

#________________________________________
# tool library: core/ and models add their sources via target_sources
add_library(${PROJECT_NAME} SHARED)

#________________________________________
# add saga_core to include directories
find_path   (SAGA_API_INCLUDE NAMES saga_api/saga_api.h         PATHS "$ENV{SAGA}/include" "/usr/include/saga" "/usr/local/include/saga")
find_library(SAGA_API_LIBRARY NAMES saga_api.lib libsaga_api.so PATHS "$ENV{SAGA}" "/usr/lib" "/usr/local/lib")
mark_as_advanced(SAGA_API_INCLUDE SAGA_API_LIBRARY)

#_CRT_SECURE_NO_WARNINGS
target_compile_definitions(${PROJECT_NAME} PUBLIC -D_TYPEDEF_BYTE -D_TYPEDEF_WORD)

target_include_directories(${PROJECT_NAME} PRIVATE "${SAGA_API_INCLUDE}")
target_link_libraries     (${PROJECT_NAME}         "${SAGA_API_LIBRARY}")

# set common compile flags
if(MSVC)
	target_compile_definitions(${PROJECT_NAME} PUBLIC -D_SAGA_MSW -DUNICODE)
else() # if(NOT MSVC) # expect g++ on Linux
#	target_compile_definitions(${PROJECT_NAME} PUBLIC -D_SAGA_LINUX)
	set_target_properties(${PROJECT_NAME} PROPERTIES COMPILE_FLAGS -fPIC)
endif()

install(TARGETS ${PROJECT_NAME} DESTINATION ${CMAKE_INSTALL_LIBDIR}/saga)


#________________________________________
add_subdirectory(core)
add_subdirectory(models)


#________________________________________
# smoke tests with saga_cmd and expected results (bash, see tests/), off by default:
#   cmake -B build -DDL_TESTS=ON && ctest --test-dir build --output-on-failure
option(DL_TESTS "Smoke tests with saga_cmd (needs bash, the test data are downloaded)" OFF)

if(DL_TESTS)
	enable_testing()
	add_subdirectory(tests)
endif()
