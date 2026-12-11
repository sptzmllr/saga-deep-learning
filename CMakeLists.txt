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

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(TOP_PROJECT ${PROJECT_NAME})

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

	target_sources            (${TARGET} PRIVATE "${HEADER}")
	target_include_directories(${TARGET} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
endfunction()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)	# compile_commands.json fuer clangd

#________________________________________
add_subdirectory(src)

