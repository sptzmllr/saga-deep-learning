// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dynamic_world.cpp                                   //
//                                                      //
//////////////////////////////////////////////////////////

#include "dynamic_world.h"
#include "dynamic_world_py.h"


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
#define DW_PACKAGES     { "numpy" }   // plus torch (DL_TORCH_REQUIREMENT)

//---------------------------------------------------------
static const SG_Char *DW_Bands[9] =   // in model order
{
	SG_T("B2"), SG_T("B3"), SG_T("B4"), SG_T("B5"), SG_T("B6"), SG_T("B7"), SG_T("B8"), SG_T("B11"), SG_T("B12")
};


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
		"and B12, all resampled to 10 m (bilinear). L2A (surface reflectance) data are not what the "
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
		"their checksums.\n"
		"\n"
		"Licenses: Dynamic World model and PyTorch port Apache 2.0. "
		"Dynamic World was produced by Google in partnership with National Geographic and the World "
		"Resources Institute."
	));

	Add_Reference("Brown, C.F., Brumby, S.P., Guzder-Williams, B., Birch, T., Hyde, S.B., Mazzariello, J., Czerwinski, W., Pasquarella, V.J., Haertel, R., Ilyushchenko, S., Schwehr, K., Weisse, M., Stolle, F., Hanson, C., Guinan, O., Moore, R., Tait, A.M.", "2022",
		"Dynamic World, Near real-time global 10 m land use land cover mapping",
		"Scientific Data, 9, 251.",
		SG_T("https://doi.org/10.1038/s41597-022-01307-4"), SG_T("doi:10.1038/s41597-022-01307-4")
	);

	Add_Reference("https://github.com/google/dynamicworld"              , SG_T("Dynamic World model on GitHub"));
	Add_Reference("https://github.com/calebrob6/dynamic_world_pytorch"  , SG_T("PyTorch port on GitHub"));
	Add_Reference("https://dynamicworld.app"                           , SG_T("Dynamic World"));

	// official Dynamic World palette
	Add_Classification_Class(0, _TL("Water"             ), SG_GET_RGB(0x41, 0x9B, 0xDF));
	Add_Classification_Class(1, _TL("Trees"             ), SG_GET_RGB(0x39, 0x7D, 0x49));
	Add_Classification_Class(2, _TL("Grass"             ), SG_GET_RGB(0x88, 0xB0, 0x53));
	Add_Classification_Class(3, _TL("Flooded vegetation"), SG_GET_RGB(0x7A, 0x87, 0xC6));
	Add_Classification_Class(4, _TL("Crops"             ), SG_GET_RGB(0xE4, 0x96, 0x35));
	Add_Classification_Class(5, _TL("Shrub and scrub"   ), SG_GET_RGB(0xDF, 0xC3, 0x5A));
	Add_Classification_Class(6, _TL("Built area"        ), SG_GET_RGB(0xC4, 0x28, 0x1B));
	Add_Classification_Class(7, _TL("Bare ground"       ), SG_GET_RGB(0xA5, 0x9B, 0x8F));
	Add_Classification_Class(8, _TL("Snow and ice"      ), SG_GET_RGB(0xB3, 0x9F, 0xE1));

	Add_Dynamic_Description(Get_Classes_Description());

	//-----------------------------------------------------
	CSG_String Names[9] =
	{
		_TL("blue"), _TL("green"), _TL("red"), _TL("red edge 1"), _TL("red edge 2"), _TL("red edge 3"),
		_TL("near infrared"), _TL("shortwave infrared 1"), _TL("shortwave infrared 2")
	};

	for(int i=0; i<9; i++)
	{
		Parameters.Add_Grid("", DW_Bands[i], CSG_String::Format("%s (%s)", DW_Bands[i], Names[i].c_str()), _TL(""), PARAMETER_INPUT);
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

	Parameters.Add_Bool("",
		"PROBS"         , _TL("Class Probabilities"),
		_TL("Also output the probability of each class."),
		false
	);

	Parameters.Add_Grid_List("PROBS",
		"PROBABILITIES" , _TL("Probabilities"),
		_TL(""),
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
	std::vector<CSG_Grid *> Bands;

	for(int i=0; i<9; i++)
	{
		Bands.push_back(Parameters(DW_Bands[i])->asGrid());
	}

	bool bProbs = Parameters("PROBS")->asBool();

	CSG_MetaData Params;

	Add_JSON( Params, "device"       , Get_Device()                         );
	Add_JSON( Params, "scale"        , Parameters("SCALE"     )->asDouble() );
	Add_JSON( Params, "offset"       , Parameters("OFFSET"    )->asDouble() );
	Add_JSON( Params, "tile_size"    , Parameters("TILE_SIZE" )->asInt()    );
	Add_JSON( Params, "margin"       , Parameters("MARGIN"    )->asInt()    );
	Add_JSON( Params, "batch_size"   , Parameters("BATCH_SIZE")->asInt()    );
	Add_JSON( Params, "probabilities", bProbs                               );

	if( !Run_Model(DW_Script, DW_PACKAGES, Bands, Params, bProbs ? 11 : 2) )
	{
		return( false );
	}

	//-----------------------------------------------------
	// band 0: classes, 1: confidence, 2-10 (optional): class probabilities
	CSG_Grid *pClasses = Parameters("CLASSES")->asGrid();

	pClasses->Set_Name(_TL("Dynamic World"));
	pClasses->Set_NoData_Value(255);

	Get_Result(0, pClasses);

	_Set_Classes_LUT(pClasses);

	CSG_Grid *pConfidence = Parameters("CONFIDENCE")->asGrid();

	if( pConfidence )
	{
		pConfidence->Set_Name(_TL("Dynamic World Confidence"));

		Get_Result(1, pConfidence);
	}

	if( bProbs )
	{
		CSG_Parameter_Grid_List *pProbabilities = Parameters("PROBABILITIES")->asGridList();

		pProbabilities->Del_Items();

		for(int b=2; b<m_Header.nBands; b++)
		{
			CSG_Grid *pGrid = SG_Create_Grid(Get_System(), SG_DATATYPE_Float);

			pGrid->Set_Name(Get_Result_Name(b, CSG_String::Format("%s %d", _TL("Class"), b - 2)));

			Get_Result(b, pGrid);

			pProbabilities->Add_Item(pGrid);
		}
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
