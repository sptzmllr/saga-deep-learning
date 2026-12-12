# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(${PROJECT_NAME} PRIVATE
	flair_lc.cpp
	flair_lc.h
)

dl_embed_file(${PROJECT_NAME} flair_lc.py FLAIR_Script)	# -> dl_flair_py.h
dl_embed_file(${PROJECT_NAME} flair_lc.json FLAIR_JSON)	# -> flair_lc_json.h, model description
