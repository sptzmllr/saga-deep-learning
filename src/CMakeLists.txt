# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 J. Spitzmueller

#________________________________________
# add all source files from the current
# directory and create the tool library
file(GLOB header_list CONFIGURE_DEPENDS *.hpp *.h)
file(GLOB source_list CONFIGURE_DEPENDS *.cpp *.c)

add_library(${PROJECT_NAME} SHARED ${header_list} ${source_list})

#________________________________________
# add saga_core to include directories
find_path   (SAGA_API_INCLUDE NAMES saga_api/saga_api.h         PATHS "$ENV{SAGA}/include" "/usr/include/saga" "/usr/local/include/saga")
find_library(SAGA_API_LIBRARY NAMES saga_api.lib libsaga_api.so PATHS "$ENV{SAGA}" "/usr/lib" "/usr/local/lib")
mark_as_advanced(SAGA_API_INCLUDE SAGA_API_LIBRARY)

#_CRT_SECURE_NO_WARNINGS
target_compile_definitions(${PROJECT_NAME} PUBLIC -D_TYPEDEF_BYTE -D_TYPEDEF_WORD)

target_include_directories(${PROJECT_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(${PROJECT_NAME} PRIVATE "${SAGA_API_INCLUDE}")

target_link_libraries     (${PROJECT_NAME}         "${SAGA_API_LIBRARY}")

# set common compile flags
if(MSVC)
	target_compile_definitions(${PROJECT_NAME} PUBLIC -D_SAGA_MSW -DUNICODE)
else() # if(NOT MSVC) # expect g++ on Linux
#	target_compile_definitions(${PROJECT_NAME} PUBLIC -D_SAGA_LINUX)
	set_target_properties(${PROJECT_NAME} PROPERTIES COMPILE_FLAGS -fPIC)
endif()

#________________________________________
# embedded files
dl_embed_file(${PROJECT_NAME} "${PROJECT_SOURCE_DIR}/resources.json" DL_Resources_JSON)

#________________________________________
install(TARGETS ${PROJECT_NAME} DESTINATION ${CMAKE_INSTALL_LIBDIR}/saga)

