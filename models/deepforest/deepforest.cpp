// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  deepforest.cpp                                      //
//                                                      //
//////////////////////////////////////////////////////////

#include "deepforest.h"
#include "deepforest_py.h"
#include "deepforest_json.h"


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// packages, references and resources: deepforest.json


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_DeepForest::CDL_DeepForest(void)
{
	Set_Name		(_TL("DeepForest Tree Crowns"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Detection of individual tree crowns in high resolution RGB imagery with DeepForest's tree "
		"model, a RetinaNet trained on aerial imagery of about 10 cm of the National Ecological "
		"Observatory Network (NEON, United States), with crowns derived from lidar and hand "
		"annotations.\n"
		"\n"
		"The model finds bounding boxes, not crown outlines: the output polygons are rectangles "
		"around the crowns, with the model's score and the box size. Optionally the box centres "
		"as tree positions and a raster of crown IDs.\n"
		"\n"
		"The imagery is processed in windows (400 x 400 cells by default, with 5 % overlap), the "
		"boxes of all windows are merged with a non maximum suppression. Input is expected as 8 bit "
		"values, other data can be stretched linearly from a given range to 0 to 255. The model "
		"works best at about 10 cm, drone imagery should be resampled to that.\n"
		"\n"
		"The Python code is part of this tool. With 'uv' (recommended) a Python environment with "
		"PyTorch and torchvision is created automatically on the first run, the model weights are "
		"downloaded from Hugging Face on the first run, too, and checked against their checksum on "
		"every run.\n"
		"\n"
		"Licenses: torchvision (Python package) BSD-3-Clause, safetensors (Python package) Apache 2.0."
	));

	Set_Model_Info(DF_JSON);   // references, resources

	Add_Dynamic_Description(Get_Resources_Description());

	//-----------------------------------------------------
	Parameters.Add_Grid("", "RED"  , _TL("Red"  ), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "GREEN", _TL("Green"), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "BLUE" , _TL("Blue" ), _TL(""), PARAMETER_INPUT);

	Parameters.Add_Shapes("",
		"CROWNS"        , _TL("Tree Crowns"),
		_TL("Bounding boxes of the detected crowns with ID, score, width, height and area."),
		PARAMETER_OUTPUT, SHAPE_TYPE_Polygon
	);

	Parameters.Add_Shapes("",
		"POSITIONS"     , _TL("Tree Positions"),
		_TL("Centres of the boxes, with ID, score and mean box size as diameter."),
		PARAMETER_OUTPUT_OPTIONAL, SHAPE_TYPE_Point
	);

	Parameters.Add_Grid("",
		"IDS"           , _TL("Crown IDs"),
		_TL("Raster of the boxes' IDs; where boxes overlap, the one with the higher score."),
		PARAMETER_OUTPUT_OPTIONAL, true, SG_DATATYPE_Int
	);

	//-----------------------------------------------------
	Parameters.Add_Node("", "MODEL", _TL("Model"), _TL(""));

	Parameters.Add_Choice("MODEL",
		"SCALING"       , _TL("Input Values"),
		_TL(""),
		CSG_String::Format("%s|%s",
			_TL("8 bit, use as is"),
			_TL("stretch range to 8 bit")
		), 0
	);

	Parameters.Add_Range("SCALING",
		"RANGE"         , _TL("Range"),
		_TL("Input values mapped to 0 and 255, same for all bands."),
		0., 255.
	);

	Parameters.Add_Double("MODEL",
		"MIN_SCORE"     , _TL("Minimum Score"),
		_TL("Boxes with a lower score are dropped. DeepForest's default is 0.1, 0.3 or more gives fewer false detections."),
		0.1, 0., true, 1., true
	);

	Parameters.Add_Double("MODEL",
		"IOU"           , _TL("Overlap Threshold"),
		_TL("Intersection over union above which overlapping boxes of neighbouring windows are merged."),
		0.4, 0., true, 1., true
	);

	Parameters.Add_Int("MODEL",
		"PATCH_SIZE"    , _TL("Window Size"),
		_TL("Cells."),
		400, 64, true
	);

	Parameters.Add_Double("MODEL",
		"PATCH_OVERLAP" , _TL("Window Overlap"),
		_TL("Fraction of the window size."),
		0.05, 0., true, 0.5, true
	);

	Parameters.Add_Int("MODEL",
		"BATCH_SIZE"    , _TL("Batch Size"),
		_TL("Windows per inference step."),
		1, 1, true
	);

	//-----------------------------------------------------
	Add_Python_Parameters();
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
int CDL_DeepForest::On_Parameters_Enable(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
{
	if( pParameter->Cmp_Identifier("SCALING") )
	{
		pParameters->Set_Enabled("RANGE", pParameter->asInt() == 1);
	}

	return( CDL_Tool_Base::On_Parameters_Enable(pParameters, pParameter) );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
bool CDL_DeepForest::On_Execute(void)
{
	double Cellsize = Get_Cellsize();

	if( Cellsize < 0.03 || Cellsize > 0.5 )   // assumes metres, just a hint
	{
		Message_Fmt("\n%s: %g\n%s\n", _TL("Cell size"), Cellsize,
			_TL("The DeepForest tree model was trained on imagery of about 10 cm.")
		);
	}

	//-----------------------------------------------------
	std::vector<CSG_Grid *> Bands =
	{
		Parameters("RED"  )->asGrid(),
		Parameters("GREEN")->asGrid(),
		Parameters("BLUE" )->asGrid()
	};

	CSG_Shapes *pPositions = Parameters("POSITIONS")->asShapes();
	CSG_Grid   *pIDs       = Parameters("IDS"      )->asGrid  ();

	CSG_MetaData Params;

	Add_JSON( Params, "device"       , Get_Device()                           );
	Add_JSON( Params, "min_score"    , Parameters("MIN_SCORE"    )->asDouble() );
	Add_JSON( Params, "iou"          , Parameters("IOU"          )->asDouble() );
	Add_JSON( Params, "patch_size"   , Parameters("PATCH_SIZE"   )->asInt   () );
	Add_JSON( Params, "patch_overlap", Parameters("PATCH_OVERLAP")->asDouble() );
	Add_JSON( Params, "batch_size"   , Parameters("BATCH_SIZE"   )->asInt   () );
	Add_JSON( Params, "positions"    , pPositions != NULL                      );
	Add_JSON( Params, "raster"       , pIDs       != NULL                      );

	if( Parameters("SCALING")->asInt() == 1 )
	{
		Add_JSON( Params, "min", Parameters("RANGE")->asRange()->Get_Min() );
		Add_JSON( Params, "max", Parameters("RANGE")->asRange()->Get_Max() );
	}
	else
	{
		Add_JSON( Params, "min", "" );   // -> null
		Add_JSON( Params, "max", "" );
	}

	Add_Resources_JSON(Params);   // weights (url, sha256) from deepforest.json

	if( !Run_Model(DF_Script, Get_Requirements(), Bands, Params, pIDs ? 1 : 0) )
	{
		return( false );
	}

	//-----------------------------------------------------
	// vector layers in the order sent: crowns, then positions (if requested)
	CSG_Shapes *pCrowns = Parameters("CROWNS")->asShapes();

	if( !Get_Result_Shapes(0, pCrowns) )
	{
		Error_Set(_TL("failed to read the crown polygons")); Free_Result(); return( false );
	}

	pCrowns->Get_Projection().Create(Bands[0]->Get_Projection());

	Message_Fmt("\n%s: %lld", _TL("trees"), (long long)pCrowns->Get_Count());

	if( pPositions && Get_Result_Shapes(1, pPositions) )
	{
		pPositions->Get_Projection().Create(Bands[0]->Get_Projection());
	}

	if( pIDs )
	{
		pIDs->Set_Name(_TL("Crown IDs"));
		pIDs->Set_NoData_Value(0);

		Get_Result(0, pIDs);
	}

	Free_Result();

	return( true );
}
