# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(${PROJECT_NAME} PRIVATE
	canopy_height.cpp
	canopy_height.h
)

dl_embed_file(${PROJECT_NAME} canopy_height.py   CH_Script)	# -> canopy_height_py.h
dl_embed_file(${PROJECT_NAME} canopy_height.json CH_JSON  )	# -> canopy_height_json.h, model description
