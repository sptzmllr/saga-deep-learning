// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//---------------------------------------------------------
#include <saga_api/saga_api.h>


//---------------------------------------------------------

CSG_String Get_Info(int i)
{
	switch( i )
	{
	case TLB_INFO_Name:	default:
		return( _TL("Deep Learning") );

	case TLB_INFO_Category:
		return( _TL("Imagery") );

	case TLB_INFO_Author:
		return( SG_T("Justus Spitzmüller") );

	case TLB_INFO_Description:
		return( _TW(
			"Pretrained deep learning models for remote sensing as SAGA tools. "
			"Each tool brings its own Python code; with uv the Python environment "
			"and the model weights are set up automatically on the first run."
		));

	case TLB_INFO_Version:
		return( "0.1" );

	case TLB_INFO_Menu_Path:
		return( _TL("Imagery") );
	}
}


//---------------------------------------------------------
#include "dl_model_run.h"
#include "dl_directory_inference.h"
#include "dl_compare.h"
#include "omnicloudmask/omnicloudmask.h"
#include "delineate_anything/delineate_anything.h"
#include "flair_lc/flair_lc.h"
#include "sen2sr/sen2sr.h"
#include "tofmapper/tofmapper.h"
#include "dynamic_world/dynamic_world.h"
#include "canopy_height/canopy_height.h"
#include "deepforest/deepforest.h"
#include "pv_segmentation/pv_segmentation.h"
#include "galileo/galileo.h"



//---------------------------------------------------------
CSG_Tool *		Create_Tool(int i)
{
	switch( i )
	{
	// 0 - 10: development tools and helpers (1 - 10 reserved)
	case  0: return( new CDL_Model_Run );
	case  1: return( new CDL_Directory_Inference );
	case  3: return( new CDL_Compare );               // 2: reserved for the cache tool (#20)

	// 11 - : models, IDs stay stable, new models get the next free ID
	case 11: return( new CDL_OmniCloudMask );
	case 12: return( new CDL_Delineate_Anything );
	case 13: return( new CDL_FLAIR );
	case 14: return( new CDL_SEN2SR );
	case 15: return( new CDL_TOFMapper );
	case 16: return( new CDL_Dynamic_World );
	case 17: return( new CDL_Canopy_Height );
	case 18: return( new CDL_DeepForest );
	case 19: return( new CDL_PV_Segmentation );
	case 20: return( new CDL_Galileo );

	//-----------------------------------------------------
	case 21: return( NULL );   // end of the list, unused IDs below are skipped
	default: return( TLB_INTERFACE_SKIP_TOOL );
	}
}


///////////////////////////////////////////////////////////
//                                                       //
//                                                       //
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
//{{AFX_SAGA

	TLB_INTERFACE

//}}AFX_SAGA
