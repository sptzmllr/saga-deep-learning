# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(${PROJECT_NAME} PRIVATE
	omnicloudmask.cpp
	omnicloudmask.h
)

dl_embed_file(${PROJECT_NAME} omnicloudmask.py OCM_Script)	# -> omnicloudmask_py.h
dl_embed_file(${PROJECT_NAME} omnicloudmask.json OCM_JSON)	# -> omnicloudmask_json.h, model description
