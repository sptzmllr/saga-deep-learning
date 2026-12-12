# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(${PROJECT_NAME} PRIVATE
	dynamic_world.cpp
	dynamic_world.h
)

dl_embed_file(${PROJECT_NAME} dynamic_world.py DW_Script)	# -> dynamic_world_py.h
dl_embed_file(${PROJECT_NAME} dw.json DW_JSON)	# -> dw_json.h, model description (references, classes, resources)
