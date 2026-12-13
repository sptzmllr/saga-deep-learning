// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_sen2sr.cpp                                       //
//                                                      //
//////////////////////////////////////////////////////////

#include "sen2sr.h"
#include "sen2sr_py.h"
#include "sen2sr_json.h"


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// The models' load.py (downloaded with the weights and executed by mlstac)
// imports matplotlib for its display function, which we never call.
// packages, references and resources: sen2sr.json

//---------------------------------------------------------
// all bands in Sentinel-2 order. SG_Char, not char: they go into
// CSG_String::Format("%s"), which expects wide strings
static const SG_Char *S2_Bands[10] =
{
	SG_T("B02"), SG_T("B03"), SG_T("B04"), SG_T("B05"), SG_T("B06"),
	SG_T("B07"), SG_T("B08"), SG_T("B8A"), SG_T("B11"), SG_T("B12")
};

// always needed: B02, B03, B04, B08
static bool S2_Required(int i)
{
	return( i == 0 || i == 1 || i == 2 || i == 6 );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_SEN2SR::CDL_SEN2SR(void)
{
	Set_Name		(_TL("SEN2SR Super-Resolution"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Super-resolution of Sentinel-2 L2A imagery with SEN2SR (ESA OpenSR). The lightweight "
		"SEN2SRLite models are used:\n"
		"- all ten bands to 2.5 m (needs all bands)\n"
		"- red, green, blue and near infrared to 2.5 m (needs only the 10 m bands)\n"
		"- the 20 m bands (red edge, B8A, SWIR) to 10 m, guided by the 10 m bands (needs all bands)\n"
		"\n"
		"All input bands must be on the same 10 m grid, so resample the 20 m bands to 10 m first. "
		"Values are expected as reflectance times 10000 (the usual L2A digital numbers), set "
		"'Reflectance Scale' otherwise. The output keeps the input's units.\n"
		"\n"
		"The output grid has four times the rows and columns, i.e. 16 times the cells: a 50 km x 50 km "
		"scene becomes 20000 x 20000 cells per band. Start with small areas.\n"
		"\n"
		"Super-resolution adds detail that is consistent with the input, not observed detail. "
		"Use it with care for anything measured at the new resolution.\n"
		"\n"
		"The Python code is part of this tool. With 'uv' (recommended) a Python environment with "
		"PyTorch, sen2sr and mlstac is created automatically on the first run, the model is "
		"downloaded from Hugging Face on the first run, too. mlstac also downloads and runs the "
		"model's own loading code.\n"
		"\n"
		"Licenses: sen2sr (Python package) MIT."
	));

	Set_Model_Info(SEN2SR_JSON);   // references, resources

	Add_Dynamic_Description(Get_Resources_Description());

	//-----------------------------------------------------
	for(int i=0; i<10; i++)
	{
		Parameters.Add_Grid("", S2_Bands[i], CSG_String::Format("%s %s", _TL("Band"), S2_Bands[i]),
			S2_Required(i) ? _TL("") : _TL("Needed by the models using all bands."),
			PARAMETER_INPUT   // the others are disabled for the RGBN model, see On_Parameters_Enable()
		);
	}

	Parameters.Add_Grid_List("",
		"OUTPUT"        , _TL("Super-Resolved Bands"),
		_TL(""),
		PARAMETER_OUTPUT, false
	);

	//-----------------------------------------------------
	Parameters.Add_Node("", "MODEL", _TL("Model"), _TL(""));

	Parameters.Add_Choice("MODEL",
		"VERSION"       , _TL("Model"),
		_TL(""),
		CSG_String::Format("{rgbn}%s|{main}%s|{rswir}%s",
			_TL("red, green, blue, NIR to 2.5 m"),
			_TL("all bands to 2.5 m"),
			_TL("20 m bands to 10 m")
		), 0
	);

	Parameters.Add_Double("MODEL",
		"SCALE"         , _TL("Reflectance Scale"),
		_TL("Input value that equals a reflectance of 1."),
		10000., 0., true
	);

	Parameters.Add_Int("MODEL",
		"MARGIN"        , _TL("Tile Margin"),
		_TL("Cells cut from each side of the 128 x 128 tiles' predictions."),
		16, 0, true, 63, true
	);

	Parameters.Add_Int("MODEL",
		"BATCH_SIZE"    , _TL("Batch Size"),
		_TL("Tiles per inference step."),
		16, 1, true
	);

	//-----------------------------------------------------
	Add_Python_Parameters();
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
int CDL_SEN2SR::On_Parameters_Enable(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
{
	if( pParameter->Cmp_Identifier("VERSION") )
	{
		bool bAll = pParameter->asInt() != 0;

		for(int i=0; i<10; i++)
		{
			if( !S2_Required(i) )
			{
				pParameters->Set_Enabled(S2_Bands[i], bAll);
			}
		}
	}

	return( CDL_Tool_Base::On_Parameters_Enable(pParameters, pParameter) );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
bool CDL_SEN2SR::On_Execute(void)
{
	int Version = Parameters("VERSION")->asInt();   // 0 = rgbn, 1 = main, 2 = rswir

	std::vector<CSG_Grid *> Bands;

	if( Version == 0 )   // model order B04, B03, B02, B08
	{
		Bands = { Parameters("B04")->asGrid(), Parameters("B03")->asGrid(), Parameters("B02")->asGrid(), Parameters("B08")->asGrid() };
	}
	else
	{
		for(int i=0; i<10; i++)
		{
			CSG_Grid *pBand = Parameters(S2_Bands[i])->asGrid();

			if( !pBand )
			{
				Error_Fmt("%s: %s", _TL("this model needs all ten bands, missing"), S2_Bands[i]); return( false );
			}

			Bands.push_back(pBand);
		}
	}

	//-----------------------------------------------------
	if( Get_Cellsize() < 9. || Get_Cellsize() > 11. )   // assumes metres, just a hint
	{
		Message_Fmt("\n%s: %g\n%s\n", _TL("Cell size"), Get_Cellsize(),
			_TL("SEN2SR expects Sentinel-2 bands on a 10 m grid.")
		);
	}

	int nOut = Version == 0 ? 4 : Version == 1 ? 10 : 6, Factor = Version == 2 ? 1 : 4;

	double GB = 2. * nOut * Get_NCells() * Factor * Factor * sizeof(float) / (1024. * 1024. * 1024.);   // Python + SAGA

	if( GB > 4. )
	{
		Message_Fmt("\n%s: ~%.1f GB\n", _TL("Warning, the output needs a lot of memory"), GB);
	}

	//-----------------------------------------------------
	CSG_MetaData Params;

	Add_JSON( Params, "device"    , Get_Device()                                      );
	Add_JSON( Params, "model"     , Parameters("VERSION"   )->asChoice()->Get_Data() );
	Add_JSON( Params, "scale"     , Parameters("SCALE"     )->asDouble()             );
	Add_JSON( Params, "margin"    , Parameters("MARGIN"    )->asInt()                );
	Add_JSON( Params, "batch_size", Parameters("BATCH_SIZE")->asInt()                );

	Add_Resources_JSON(Params);   // model URLs from sen2sr.json

	if( !Run_Model(SEN2SR_Script, Get_Requirements(), Bands, Params, -1, true) )
	{
		return( false );
	}

	//-----------------------------------------------------
	CSG_Grid_System System = Get_Result_System();

	CSG_Parameter_Grid_List *pOutput = Parameters("OUTPUT")->asGridList();

	pOutput->Del_Items();

	for(int b=0; b<m_Header.nBands; b++)
	{
		CSG_Grid *pGrid = SG_Create_Grid(System, SG_DATATYPE_Float);

		if( !pGrid || !Get_Result(b, pGrid) )
		{
			delete pGrid; Free_Result();

			Error_Set(_TL("could not create the output grid (memory?)")); return( false );
		}

		pGrid->Set_Name(CSG_String::Format("%s [%g m]",
			Get_Result_Name(b, CSG_String::Format("%s %d", _TL("Band"), b + 1)).c_str(), System.Get_Cellsize()
		));

		pGrid->Get_Projection().Create(Bands[0]->Get_Projection());

		pOutput->Add_Item(pGrid);
	}

	Free_Result();

	return( true );
}
