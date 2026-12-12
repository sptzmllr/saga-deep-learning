# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(${PROJECT_NAME} PRIVATE
	sen2sr.cpp
	sen2sr.h
)

dl_embed_file(${PROJECT_NAME} sen2sr.py SEN2SR_Script)	# -> sen2sr_py.h
dl_embed_file(${PROJECT_NAME} sen2sr.json SEN2SR_JSON)	# -> sen2sr_json.h, model description
