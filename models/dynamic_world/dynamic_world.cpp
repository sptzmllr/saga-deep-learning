// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dynamic_world.cpp                                   //
//                                                      //
//////////////////////////////////////////////////////////

#include "dynamic_world.h"
#include "dynamic_world_py.h"
#include "dw_json.h"


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
static const SG_Char *DW_Bands[9] =   // in model order
{
	SG_T("B2"), SG_T("B3"), SG_T("B4"), SG_T("B5"), SG_T("B6"), SG_T("B7"), SG_T("B8"), SG_T("B11"), SG_T("B12")
};

static bool DW_Is_20m(int i)   // B5, B6, B7, B11, B12
{
	return( i == 3 || i == 4 || i == 5 || i == 7 || i == 8 );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_Dynamic_World::CDL_Dynamic_World(void)
{
	Set_Name		(_TL("Dynamic World"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Land use and land cover classification of Sentinel-2 L1C scenes with Dynamic World, "
		"the model behind Google's near real-time global 10 m land cover product, made by Google "
		"in partnership with National Geographic and the World Resources Institute. "
		"This tool runs the PyTorch port of the published model, whose results match the original "
		"TensorFlow model.\n"
		"\n"
		"Input are the nine Sentinel-2 L1C (top of atmosphere) bands B2, B3, B4, B5, B6, B7, B8, B11 "
		"and B12 as they come: the 10 m bands B2, B3, B4 and B8 define the grid system, the 20 m bands "
		"are resampled to it (bilinear), as Dynamic World expects. L2A (surface reflectance) data are not what the "
		"model was trained on. Since processing baseline 04.00 (25 January 2022) L1C products carry "
		"an offset of 1000, set the offset to -1000 for such data unless they are harmonized already "
		"(as e.g. in Earth Engine's COPERNICUS/S2_HARMONIZED).\n"
		"\n"
		"The tool classifies a single scene. The Dynamic World product in Earth Engine also masks "
		"clouds and was made with a production model that may differ, so results are similar, but "
		"not identical. Clouds and their shadows should be masked before, e.g. with OmniCloudMask.\n"
		"\n"
		"The Python code is part of this tool. With 'uv' (recommended) a Python environment with "
		"PyTorch is created automatically on the first run. The model code and weights (about 1 MB) "
		"are downloaded from a fixed version of the PyTorch port on the first run and checked against "
		"their checksums on every run.\n"
		"\n"
		"Licenses: Dynamic World model and PyTorch port Apache 2.0. "
		"Dynamic World was produced by Google in partnership with National Geographic and the World "
		"Resources Institute."
	));

	// references and classes (official Dynamic World palette) from dw.json
	Set_Model_Info(DW_JSON);

	Add_Dynamic_Description(Get_Classes_Description  ());
	Add_Dynamic_Description(Get_Resources_Description());

	//-----------------------------------------------------
	CSG_String Names[9] =
	{
		_TL("blue"), _TL("green"), _TL("red"), _TL("red edge 1"), _TL("red edge 2"), _TL("red edge 3"),
		_TL("near infrared"), _TL("shortwave infrared 1"), _TL("shortwave infrared 2")
	};

	// 10 m bands on the tool's grid system, the 20 m bands on their own
	// (choose the same system if all bands are on 10 m already)
	Parameters.Add_Grid_System("", "SYSTEM_20M", _TL("20 m Bands"),
		_TL("Grid system of the bands B5, B6, B7, B11 and B12. Bands not on the 10 m grid system are resampled to it (bilinear).")
	);

	for(int i=0; i<9; i++)
	{
		Parameters.Add_Grid(DW_Is_20m(i) ? "SYSTEM_20M" : "", DW_Bands[i],
			CSG_String::Format("%s (%s)", DW_Bands[i], Names[i].c_str()), _TL(""), PARAMETER_INPUT
		);
	}

	Parameters.Add_Grid("",
		"CLASSES"       , _TL("Land Cover"),
		_TL("0 water, 1 trees, 2 grass, 3 flooded vegetation, 4 crops, 5 shrub and scrub, 6 built area, 7 bare ground, 8 snow and ice"),
		PARAMETER_OUTPUT, true, SG_DATATYPE_Byte
	);

	Parameters.Add_Grid("",
		"CONFIDENCE"    , _TL("Confidence"),
		_TL("Probability of the predicted class."),
		PARAMETER_OUTPUT_OPTIONAL
	);

	Parameters.Add_Grids("",
		"PROBABILITIES" , _TL("Class Probabilities"),
		_TL("Probability of each class, one grid per class, with the class value and name as attributes."),
		PARAMETER_OUTPUT_OPTIONAL
	);

	//-----------------------------------------------------
	Parameters.Add_Node("", "MODEL", _TL("Model"), _TL(""));

	Parameters.Add_Double("MODEL",
		"SCALE"         , _TL("Reflectance Scale"),
		_TL("Input value that equals a reflectance of 1."),
		10000., 0., true
	);

	Parameters.Add_Double("MODEL",
		"OFFSET"        , _TL("Offset"),
		_TL("Added to the input values before scaling. Use -1000 for L1C products of processing baseline 04.00 or newer (since 25 January 2022) that are not harmonized."),
		0.
	);

	Parameters.Add_Int("MODEL",
		"TILE_SIZE"     , _TL("Tile Size"),
		_TL("Cells, edge length of the tiles the grid is processed in. Larger tiles need more memory."),
		1024, 64, true
	);

	Parameters.Add_Int("MODEL",
		"MARGIN"        , _TL("Tile Margin"),
		_TL("Cells cut from each side of the tiles' predictions."),
		32, 0, true
	);

	Parameters.Add_Int("MODEL",
		"BATCH_SIZE"    , _TL("Batch Size"),
		_TL("Tiles per inference step. Increase with enough GPU memory."),
		1, 1, true
	);

	//-----------------------------------------------------
	Add_Python_Parameters();
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
int CDL_Dynamic_World::On_Parameters_Enable(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
{
	if( pParameter->Cmp_Identifier("PROBS") )
	{
		pParameters->Set_Enabled("PROBABILITIES", pParameter->asBool());
	}

	return( CDL_Tool_Base::On_Parameters_Enable(pParameters, pParameter) );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
bool CDL_Dynamic_World::On_Execute(void)
{
	double Cellsize = Get_Cellsize();

	if( Cellsize < 5. || Cellsize > 20. )   // assumes metres, just a hint
	{
		Message_Fmt("\n%s: %g\n%s\n", _TL("Cell size"), Cellsize,
			_TL("Dynamic World was trained on Sentinel-2 bands resampled to 10 m.")
		);
	}

	//-----------------------------------------------------
	std::vector<CSG_Grid *> Bands; std::unique_ptr<CSG_Grid> Resampled[9];

	for(int i=0; i<9; i++)
	{
		CSG_Grid *pBand = Get_On_System(Parameters(DW_Bands[i])->asGrid(), Resampled[i]);

		if( !pBand )
		{
			Error_Fmt("%s: %s", _TL("failed to resample band"), DW_Bands[i]); return( false );
		}

		Bands.push_back(pBand);
	}

	//-----------------------------------------------------
	CSG_Grids *pProbabilities = Parameters("PROBABILITIES")->asGrids();   // optional, requested if not NULL
	
	bool bProbs = pProbabilities != NULL;
	CSG_MetaData Params;

	Add_JSON( Params, "device"       , Get_Device()                         );
	Add_JSON( Params, "scale"        , Parameters("SCALE"     )->asDouble() );
	Add_JSON( Params, "offset"       , Parameters("OFFSET"    )->asDouble() );
	Add_JSON( Params, "tile_size"    , Parameters("TILE_SIZE" )->asInt()    );
	Add_JSON( Params, "margin"       , Parameters("MARGIN"    )->asInt()    );
	Add_JSON( Params, "batch_size"   , Parameters("BATCH_SIZE")->asInt()    );
	Add_JSON( Params, "probabilities", bProbs                               );

	Add_Resources_JSON(Params);   // model code and weights (url, sha256) from dw.json

	if( !Run_Model(DW_Script, Get_Requirements(), Bands, Params, bProbs ? 11 : 2) )
	{
		return( false );
	}

	//-----------------------------------------------------
	// band 0: classes, 1: confidence, 2-10 (optional): class probabilities
	CSG_Grid *pClasses = Parameters("CLASSES")->asGrid();

	pClasses->Set_Name(_TL("Dynamic World"));

	Get_Result(0, pClasses);

	_Set_Classes_LUT(pClasses);
	pClasses->Set_NoData_Value(255);

	CSG_Grid *pConfidence = Parameters("CONFIDENCE")->asGrid();

	if( pConfidence )
	{
		pConfidence->Set_Name(_TL("Dynamic World Confidence"));

		Get_Result(1, pConfidence);
	}

	if( bProbs && !_Get_Probabilities(pProbabilities) )
	{
		Free_Result();

		return( false );
	}

	Free_Result();

	return( true );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
void CDL_Dynamic_World::_Set_Classes_LUT(CSG_Grid *pClasses)
{
	CSG_Table *pLUT = DataObject_Get_Classification(pClasses);

	if( pLUT )
	{
		CSG_Table LUT = Get_Classes_LUT();

		pLUT->Assign(&LUT);

		DataObject_Set_Classification(pClasses, pLUT);
	}
}

//---------------------------------------------------------
// bands 1-11 of the result: one grid per class, attributes
// are the class value (as Z) and the class name
bool CDL_Dynamic_World::_Get_Probabilities(CSG_Grids *pProbabilities)
{
	CSG_Table Attributes;

	Attributes.Add_Field("Value", SG_DATATYPE_Int   );
	Attributes.Add_Field("Name" , SG_DATATYPE_String);

	for(int b=2; b<m_Header.nBands; b++)
	{
		CSG_Table_Record *pRecord = Attributes.Add_Record();

		pRecord->Set_Value(0, b - 2);
		pRecord->Set_Value(1, Get_Result_Name(b, CSG_String::Format("%s %d", _TL("Class"), b - 1)));
	}

	if( !pProbabilities->Create(Get_System(), Attributes, 0, SG_DATATYPE_Float, true) || pProbabilities->Get_NZ() != m_Header.nBands - 2 )
	{
		Error_Set(_TL("failed to create the grid collection of class probabilities")); return( false );
	}

	pProbabilities->Set_Z_Name_Field(1);
	pProbabilities->Set_Name(_TL("Class Probabilities"));

	for(int b=2; b<m_Header.nBands && Process_Get_Okay(); b++)
	{
		Get_Result(b, pProbabilities->Get_Grid_Ptr(b - 2));
	}

	return( true );
}
