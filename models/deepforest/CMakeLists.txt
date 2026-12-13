# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(${PROJECT_NAME} PRIVATE
	deepforest.cpp
	deepforest.h
)

dl_embed_file(${PROJECT_NAME} deepforest.py   DF_Script)	# -> deepforest_py.h
dl_embed_file(${PROJECT_NAME} deepforest.json DF_JSON  )	# -> deepforest_json.h, model description
