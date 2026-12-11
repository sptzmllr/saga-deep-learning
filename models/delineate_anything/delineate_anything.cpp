// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_delineate_anything.cpp                           //
//                                                      //
//////////////////////////////////////////////////////////

#include "delineate_anything.h"
#include "delineate_anything_py.h"


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// opencv-python comes with ultralytics
#define DELANY_PACKAGES     { "ultralytics>=8.3,<9", "huggingface_hub" }


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_Delineate_Anything::CDL_Delineate_Anything(void)
{
	Set_Name		(_TL("Delineate Anything"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Agricultural field boundaries with Delineate Anything, a YOLO based instance segmentation "
		"model trained on field boundaries from imagery with 0.25 to 10 m resolution. The result is "
		"a grid of field identifiers and optionally the fields as polygons.\n"
		"\n"
		"Input is red, green and blue. Each band is stretched linearly to 8 bit, either between its "
		"1st and 99th percentile (automatic, as the reference pipeline does) or between a given range, "
		"e.g. 0 to 3000 for Sentinel-2 surface reflectance. 8 bit input is used as is. Grids with a "
		"cell size of 4 m or less are upscaled by 2 before inference, as in the reference pipeline.\n"
		"\n"
		"This is a simplified version of the reference pipeline: fields are taken from the tile in "
		"whose centre they lie, so fields larger than about half a tile (2.5 km at 10 m) may be cut. "
		"There is no smoothing, seam merging or filtering of giant polygons.\n"
		"\n"
		"The Python code is part of this tool. With 'uv' (recommended) a Python environment with "
		"Ultralytics and PyTorch is created automatically on the first run, which needs an internet "
		"connection and can take a few minutes. The model weights are downloaded from Hugging Face "
		"on the first run, too.\n"
		"\n"
		"Licenses: Delineate Anything code and model weights AGPL-3.0, Ultralytics AGPL-3.0."
	));

	Add_Reference("Lavreniuk, M., Kussul, N., Shelestov, A., Yailymov, B., Salii, Y., Kuzin, V., Szantoi, Z.", "2025",
		"Delineate Anything: Resolution-Agnostic Field Boundary Delineation on Satellite Imagery",
		"arXiv:2504.02534.",
		SG_T("https://arxiv.org/abs/2504.02534"), SG_T("arXiv")
	);

	Add_Reference("https://github.com/Lavreniuk/Delineate-Anything"     , SG_T("Delineate Anything on GitHub"));
	Add_Reference("https://huggingface.co/MykolaL/DelineateAnything"    , SG_T("Model weights on Hugging Face"));

	//-----------------------------------------------------
	Parameters.Add_Grid("", "RED"  , _TL("Red"  ), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "GREEN", _TL("Green"), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "BLUE" , _TL("Blue" ), _TL(""), PARAMETER_INPUT);

	Parameters.Add_Grid("",
		"FIELDS"        , _TL("Fields"),
		_TL("Field identifiers, no data outside fields."),
		PARAMETER_OUTPUT, true, SG_DATATYPE_Int
	);

	Parameters.Add_Grid("",
		"CONFIDENCE"    , _TL("Confidence"),
		_TL("Model confidence of the field a cell belongs to."),
		PARAMETER_OUTPUT_OPTIONAL, true, SG_DATATYPE_Float
	);

	Parameters.Add_Shapes("",
		"POLYGONS"      , _TL("Field Polygons"),
		_TL("The fields vectorized with the tool 'Vectorizing Grid Classes'."),
		PARAMETER_OUTPUT_OPTIONAL, SHAPE_TYPE_Polygon
	);

	//-----------------------------------------------------
	Parameters.Add_Node("", "MODEL", _TL("Model"), _TL(""));

	Parameters.Add_Choice("MODEL",
		"VERSION"       , _TL("Model"),
		_TL("v2 is clearly the most accurate, S is small and fast."),
		CSG_String::Format("{v2}%s|{v1}%s|{s}%s",
			_TL("Delineate Anything v2 (125 MB)"),
			_TL("Delineate Anything (125 MB)"),
			_TL("Delineate Anything S (18 MB)")
		), 0
	);

	Parameters.Add_Choice("MODEL",
		"SCALING"       , _TL("Scaling"),
		_TL(""),
		CSG_String::Format("%s|%s",
			_TL("automatic (1st to 99th percentile, 8 bit as is)"),
			_TL("range")
		), 0
	);

	Parameters.Add_Range("SCALING",
		"RANGE"         , _TL("Range"),
		_TL("Input values mapped to 0 and 255, same for all bands."),
		0., 3000.
	);

	Parameters.Add_Choice("MODEL",
		"SUPER_RES"     , _TL("Upscaling"),
		_TL("Factor the grid is enlarged by before inference. 'automatic' is 2 for cell sizes of 4 m or less, otherwise 1."),
		CSG_String::Format("{0}%s|{1}1|{2}2|{4}4", _TL("automatic")), 0
	);

	Parameters.Add_Double("MODEL",
		"MIN_CONF"      , _TL("Minimum Confidence"),
		_TL(""),
		0.15, 0.01, true, 1., true
	);

	Parameters.Add_Double("MODEL",
		"MIN_AREA"      , _TL("Minimum Area"),
		_TL("Square map units (square metres for projected grids), smaller fields are removed."),
		2500., 0., true
	);

	Parameters.Add_Int("MODEL",
		"BATCH_SIZE"    , _TL("Batch Size"),
		_TL("Tiles per inference step, roughly 1 GB of GPU memory each."),
		8, 1, true
	);

	//-----------------------------------------------------
	Add_Python_Parameters();
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
int CDL_Delineate_Anything::On_Parameters_Enable(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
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
bool CDL_Delineate_Anything::On_Execute(void)
{
	std::vector<CSG_Grid *> Bands =
	{
		Parameters("RED"  )->asGrid(),
		Parameters("GREEN")->asGrid(),
		Parameters("BLUE" )->asGrid()
	};

	double Cellsize = Get_Cellsize();

	if( Cellsize > 10.5 )   // assumes metres, just a hint
	{
		Message_Fmt("\n%s: %g\n%s\n", _TL("Cell size"), Cellsize,
			_TL("Delineate Anything was trained on imagery with 0.25 to 10 m resolution.")
		);
	}

	//-----------------------------------------------------
	// scaling: automatic = percentiles, but 8 bit input as is (as the reference pipeline)
	CSG_MetaData Params;

	Add_JSON( Params, "device"          , Get_Device()                                          );
	Add_JSON( Params, "model"           , Parameters("VERSION"   )->asChoice()->Get_Data()     );
	Add_JSON( Params, "super_resolution", Parameters("SUPER_RES" )->asChoice()->Get_Data().asInt() );
	Add_JSON( Params, "confidence"      , Parameters("MIN_CONF"  )->asDouble()                 );
	Add_JSON( Params, "min_area"        , Parameters("MIN_AREA"  )->asDouble()                 );
	Add_JSON( Params, "batch_size"      , Parameters("BATCH_SIZE")->asInt()                    );

	// per band min/max, null = percentiles
	double Min = 0., Max = 0.; bool bRange = true;

	if( Parameters("SCALING")->asInt() == 1 )
	{
		Min = Parameters("RANGE")->asRange()->Get_Min();
		Max = Parameters("RANGE")->asRange()->Get_Max();
	}
	else if( Bands[0]->Get_Type() == SG_DATATYPE_Byte
	     &&  Bands[1]->Get_Type() == SG_DATATYPE_Byte
	     &&  Bands[2]->Get_Type() == SG_DATATYPE_Byte )
	{
		Min = 0.; Max = 255.;
	}
	else
	{
		bRange = false;
	}

	if( bRange )
	{
		CSG_MetaData *pMin = Add_JSON_Array(Params, "min");
		CSG_MetaData *pMax = Add_JSON_Array(Params, "max");

		for(int i=0; i<3; i++)
		{
			Add_JSON(*pMin, "item", Min);
			Add_JSON(*pMax, "item", Max);
		}
	}
	else
	{
		Add_JSON( Params, "min", "" );
		Add_JSON( Params, "max", "" );
	}

	if( !Run_Model(DelAny_Script, DELANY_PACKAGES, Bands, Params, 2) )
	{
		return( false );
	}

	//-----------------------------------------------------
	CSG_Grid *pFields = Parameters("FIELDS")->asGrid();

	pFields->Set_Name(_TL("Fields"));
	pFields->Set_NoData_Value(0.);   // background

	Get_Result(0, pFields);

	CSG_Grid *pConfidence = Parameters("CONFIDENCE")->asGrid();

	if( pConfidence )
	{
		pConfidence->Set_Name(_TL("Field Confidence"));

		Get_Result(1, pConfidence);
	}

	Free_Result();

	//-----------------------------------------------------
	CSG_Shapes *pPolygons = Parameters("POLYGONS")->asShapes();

	if( pPolygons && !_Vectorize(pFields, pPolygons) )
	{
		Message_Add(_TL("Vectorizing the fields failed, the field grid is complete though."));
	}

	return( true );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// 'Vectorizing Grid Classes' from shapes_grid, all classes,
// one (multi-)polygon per field identifier
bool CDL_Delineate_Anything::_Vectorize(CSG_Grid *pFields, CSG_Shapes *pPolygons)
{
	Process_Set_Text(_TL("vectorizing fields"));

	bool bResult;

	SG_RUN_TOOL(bResult, "shapes_grid", 6,
		   SG_TOOL_PARAMETER_SET("GRID"     , pFields  )
		&& SG_TOOL_PARAMETER_SET("POLYGONS" , pPolygons)
		&& SG_TOOL_PARAMETER_SET("CLASS_ALL", 1        )
	)

	if( bResult )
	{
		pPolygons->Set_Name(_TL("Field Polygons"));
	}

	return( bResult );
}
