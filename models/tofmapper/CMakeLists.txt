# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(${PROJECT_NAME} PRIVATE
	tofmapper.cpp
	tofmapper.h
)

dl_embed_file(${PROJECT_NAME} tofmapper.py TOFMapper_Script)	# -> tofmapper_py.h
dl_embed_file(${PROJECT_NAME} tofmapper.json TOF_JSON)	# -> tofmapper_json.h, model description
