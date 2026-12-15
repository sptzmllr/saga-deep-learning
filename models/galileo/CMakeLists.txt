# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(${PROJECT_NAME} PRIVATE
	galileo.cpp
	galileo.h
)

dl_embed_file(${PROJECT_NAME} galileo.py   Galileo_Script)	# -> galileo_py.h
dl_embed_file(${PROJECT_NAME} galileo.json GALILEO_JSON  )	# -> galileo_json.h, model description
