# SPDX-License-Identifier: GPL-3.0-or-later

# model headers are included with their folder: #include "flair/dl_flair.h"
target_include_directories(${PROJECT_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

add_subdirectory(omnicloudmask)
add_subdirectory(delineate_anything)
add_subdirectory(flair_lc)
add_subdirectory(sen2sr)
add_subdirectory(tofmapper)
add_subdirectory(dynamic_world)
add_subdirectory(canopy_height)
add_subdirectory(deepforest)
add_subdirectory(pv_segmentation)
add_subdirectory(galileo)
