# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 J. Spitzmueller

#________________________________________
# shared code: TLB interface, process handling, tool base class
target_sources(${PROJECT_NAME} PRIVATE
	TLB_Interface.cpp
	dl_process.cpp     dl_process.h
	dl_tool_base.cpp   dl_tool_base.h
	dl_model_run.cpp   dl_model_run.h
	dl_directory_inference.cpp dl_directory_inference.h
)

# models include "dl_tool_base.h" etc. without path
target_include_directories(${PROJECT_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

#________________________________________
# embedded files
dl_embed_file(${PROJECT_NAME} dl_protocol.py                         DL_Protocol_Script)	# -> dl_protocol_py.h
dl_embed_file(${PROJECT_NAME} "${PROJECT_SOURCE_DIR}/resources.json" DL_Resources_JSON )	# -> resources_json.h
