# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(${PROJECT_NAME} PRIVATE
	delineate_anything.cpp
	delineate_anything.h
)

dl_embed_file(${PROJECT_NAME} delineate_anything.py DelAny_Script)	# -> delineate_anything_py.h
dl_embed_file(${PROJECT_NAME} delineate_anything.json DelAny_JSON)	# -> delineate_anything_json.h, model description
