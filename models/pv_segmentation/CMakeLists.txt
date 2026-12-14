# SPDX-License-Identifier: GPL-3.0-or-later

target_sources(${PROJECT_NAME} PRIVATE
	pv_segmentation.cpp
	pv_segmentation.h
)

dl_embed_file(${PROJECT_NAME} pv_segmentation.py   PV_Script)	# -> pv_segmentation_py.h
dl_embed_file(${PROJECT_NAME} pv_segmentation.json PV_JSON  )	# -> pv_segmentation_json.h, model description
