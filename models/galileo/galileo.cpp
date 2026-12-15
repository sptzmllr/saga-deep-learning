// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  galileo.cpp                                         //
//                                                      //
//////////////////////////////////////////////////////////

#include "galileo.h"
#include "galileo_py.h"
#include "galileo_json.h"


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// packages, references and resources: galileo.json


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_Galileo::CDL_Galileo(void)
{
	Set_Name		(_TL("Galileo Embeddings"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Embeddings of Sentinel-1 and Sentinel-2 time series with Galileo, a pretrained remote sensing "
		"encoder (Tseng et al. 2025). For every cell the time series goes through the encoder (patch "
		"size 1, i.e. cell by cell, as in the authors' embedding example), the output is a vector of "
		"128 values (nano model; more for the larger models) describing the cell's spectral, radar and "
		"temporal behaviour.\n"
		"\n"
		"Embeddings are not a map by themselves. They are meant as input for further analysis with few "
		"labels: supervised classification, regression against field measurements, clustering.\n"
		"\n"
		"Input: one grid collection per time step, consecutive months starting with the given month, "
		"up to 24. Sentinel-2: 10 bands in the order B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12, as "
		"Level-1C top of atmosphere digital numbers (0 to 10000) as in Earth Engine's "
		"COPERNICUS/S2_HARMONIZED, which Galileo was pretrained on. 'Harmonized' means: scenes of "
		"processing baseline 04.00 and later (from 25 January 2022) have their offset of 1000 removed, "
		"subtract it from such data yourself. Level-2A works too, but differs from what the model has "
		"seen. Per month, the pretraining data took a cloud and shadow masked mosaic with the least "
		"cloudy scenes on top. Sentinel-1 (optional): VV and VH backscatter in dB, in the pretraining "
		"data the median of the month. All at 10 m. Galileo takes up to 24 time steps, but was "
		"pretrained on sequences of up to 12, so one year per run is closest to its training. "
		"Missing values (clouds, gaps, a month without data as a collection of NoData) are masked and "
		"do not enter the embedding.\n"
		"\n"
		"Output: the mean over all time steps, and optionally one embedding per time step. The latter "
		"still carries information of the whole series, since the encoder relates all time steps to "
		"each other. The band groups taken can be restricted to Sentinel-1 or Sentinel-2 tokens.\n"
		"\n"
		"The Python code is part of this tool. With 'uv' (recommended) a Python environment with PyTorch "
		"is created automatically on the first run. Galileo's model code, configuration, weights and the "
		"normalization statistics of its pretraining data are downloaded on the first run, too, and "
		"checked against their checksums on every run.\n"
		"\n"
		"Licenses: Galileo code and weights MIT, einops (Python package) MIT."
	));

	Set_Model_Info(GALILEO_JSON);   // references, resources

	Add_Dynamic_Description(Get_Resources_Description());

	//-----------------------------------------------------
	Parameters.Add_Grids_List("",
		"S2"            , _TL("Sentinel-2"),
		_TL("One grid collection per month, bands B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12."),
		PARAMETER_INPUT
	);

	Parameters.Add_Grids_List("",
		"S1"            , _TL("Sentinel-1"),
		_TL("One grid collection per month, bands VV and VH in dB. Same number of months as Sentinel-2."),
		PARAMETER_INPUT_OPTIONAL
	);

	Parameters.Add_Grids("",
		"EMBEDDINGS"    , _TL("Embeddings"),
		_TL("Mean embedding over all months."),
		PARAMETER_OUTPUT
	);

	Parameters.Add_Grids_List("",
		"MONTHLY"       , _TL("Monthly Embeddings"),
		_TL("One embedding per month."),
		PARAMETER_OUTPUT, false
	);

	//-----------------------------------------------------
	Parameters.Add_Node("", "MODEL", _TL("Model"), _TL(""));

	Parameters.Add_Choice("MODEL",
		"SIZE"          , _TL("Model"),
		_TL("Galileo's model sizes. nano runs well on a CPU."),
		CSG_String::Format("%s|%s|%s",
			SG_T("nano"),
			SG_T("tiny"),
			SG_T("base")
		), 0
	);

	CSG_Parameter_Choice *pMonths = Parameters.Add_Choice("MODEL",
		"START_MONTH"   , _TL("First Month"),
		_TL("Calendar month of the first time step; the following ones are consecutive months."),
		""
	)->asChoice();

	CSG_DateTime dt("2025-01-01");
	for( int m=CSG_DateTime::Month::Jan; m<=CSG_DateTime::Month::Dec; m++ )
	{
		dt.Set_Month(m);
		pMonths->Add_Item( dt.Format("%B").c_str(), CSG_String::Format("%d",dt.Get_Month(false)));
	}
	pMonths->Set_Value(0);
	

	Parameters.Add_Choice("MODEL",
		"GROUPS"        , _TL("Tokens"),
		_TL("Band groups whose tokens are averaged."),
		CSG_String::Format("%s|%s|%s",
			_TL("all"),
			_TL("Sentinel-1 only"),
			_TL("Sentinel-2 only")
		), 0
	);

	Parameters.Add_Bool("MODEL",
		"PER_MONTH"     , _TL("Monthly Embeddings"),
		_TL("Also an embedding per month. Needs as many times the memory as there are months."),
		false
	);

	Parameters.Add_Int("MODEL",
		"BATCH_SIZE"    , _TL("Batch Size"),
		_TL("Cells per inference step."),
		1024, 1, true
	);

	//-----------------------------------------------------
	Add_Python_Parameters();
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
int CDL_Galileo::On_Parameters_Enable(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
{
	if( pParameter->Cmp_Identifier("PER_MONTH") )
	{
		pParameters->Set_Enabled("MONTHLY", pParameter->asBool());
	}

	return( CDL_Tool_Base::On_Parameters_Enable(pParameters, pParameter) );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
bool CDL_Galileo::On_Execute(void)
{
	CSG_Parameter_Grids_List *pS2 = Parameters("S2")->asGridsList();
	CSG_Parameter_Grids_List *pS1 = Parameters("S1")->asGridsList();

	int nMonths = pS2->Get_Item_Count(); bool bS1 = pS1->Get_Item_Count() > 0;

	if( nMonths < 1 || nMonths > 24 )
	{
		Error_Fmt("%s: %d", _TL("Galileo takes 1 to 24 months of Sentinel-2, got"), nMonths); return( false );
	}

	if( bS1 && pS1->Get_Item_Count() != nMonths )
	{
		Error_Fmt("%s (%d / %d)", _TL("Sentinel-1 and Sentinel-2 need the same number of months"), pS1->Get_Item_Count(), nMonths); return( false );
	}

	if( nMonths > 12 )   // the model takes up to 24, but was pretrained on up to 12
	{
		Message_Fmt("\n%s: %d\n%s\n", _TL("Months"), nMonths,
			_TL("Galileo was pretrained on sequences of up to 12 time steps. Longer series work, but are outside of what the model has seen; consider one run per year.")
		);
	}

	if( fabs(Get_Cellsize() - 10.) > 0.01 )   // assumes metres, just a hint
	{
		Message_Fmt("\n%s: %g\n%s\n", _TL("Cell size"), Get_Cellsize(), _TL("Galileo was pretrained on 10 m."));
	}

	//-----------------------------------------------------
	// bands: all Sentinel-2 months (10 bands each), then all Sentinel-1 months (2 bands each)
	std::vector<CSG_Grid *> Bands;

	for(int t=0; t<nMonths; t++)
	{
		CSG_Grids *pGrids = pS2->Get_Grids(t);

		if( pGrids->Get_NZ() != 10 )
		{
			Error_Fmt("%s %d: %d %s", _TL("Sentinel-2, month"), t + 1, pGrids->Get_NZ(), _TL("bands, expected 10 (B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12)")); return( false );
		}

		for(int b=0; b<10; b++) { Bands.push_back(pGrids->Get_Grid_Ptr(b)); }
	}

	for(int t=0; bS1 && t<nMonths; t++)
	{
		CSG_Grids *pGrids = pS1->Get_Grids(t);

		if( pGrids->Get_NZ() != 2 )
		{
			Error_Fmt("%s %d: %d %s", _TL("Sentinel-1, month"), t + 1, pGrids->Get_NZ(), _TL("bands, expected 2 (VV, VH)")); return( false );
		}

		for(int b=0; b<2; b++) { Bands.push_back(pGrids->Get_Grid_Ptr(b)); }
	}

	bool bMonthly = Parameters("PER_MONTH")->asBool();

	if( bMonthly )
	{
		double MB = (double)Get_System().Get_NCells() * 128. * (nMonths + 1) * 4. / (1024. * 1024.);

		Message_Fmt("\n%s: %.0f MB (nano)", _TL("memory for the embeddings"), MB);
	}

	//-----------------------------------------------------
	CSG_MetaData Params;

	const char *Size  [3] = { "nano", "tiny", "base" };
	const char *Groups[3] = { "all", "s1", "s2" };

	Add_JSON( Params, "device"     , Get_Device()                                );
	Add_JSON( Params, "size"       , Size  [Parameters("SIZE"  )->asInt()]       );
	Add_JSON( Params, "groups"     , Groups[Parameters("GROUPS")->asInt()]       );
	Add_JSON( Params, "timesteps"  , nMonths                                     );
	Add_JSON( Params, "s1"         , bS1                                         );
	Add_JSON( Params, "start_month", Parameters("START_MONTH")->asChoice()->Get_Data().asInt());
	Add_JSON( Params, "per_time"   , bMonthly                                    );
	Add_JSON( Params, "batch_size" , Parameters("BATCH_SIZE" )->asInt()          );

	Add_Resources_JSON(Params);   // code, configuration, weights, normalization from galileo.json

	if( !Run_Model(Galileo_Script, Get_Requirements(), Bands, Params, -1) )
	{
		return( false );
	}

	//-----------------------------------------------------
	int nDims = m_Header.nBands / (bMonthly ? nMonths + 1 : 1);

	if( nDims < 1 || nDims * (bMonthly ? nMonths + 1 : 1) != m_Header.nBands )
	{
		Error_Fmt("%s: %d", _TL("unexpected number of result bands"), m_Header.nBands); Free_Result(); return( false );
	}

	_Get_Embeddings(Parameters("EMBEDDINGS")->asGrids(), 0, nDims, _TL("Galileo Embeddings"));

	CSG_Parameter_Grids_List *pMonthly = Parameters("MONTHLY")->asGridsList();

	if( bMonthly )
	{
		for(int t=0; t<nMonths; t++)
		{
			CSG_Grids *pGrids = SG_Create_Grids();

			// calendar month of this step: the choice lists January to December
			int Month = (Parameters("START_MONTH")->asChoice()->Get_Data().asInt() - 1 + t) % 12 + 1;

			CSG_String Name = CSG_String::Format("%s, %s (%s %d)", _TL("Galileo Embeddings"),
				Parameters("START_MONTH")->asChoice()->Get_Item(Month - 1), _TL("step"), t + 1
			);

			_Get_Embeddings(pGrids, (t + 1) * nDims, nDims, Name, Month, t + 1);

			pMonthly->Add_Item(pGrids);
		}
	}

	Free_Result();

	return( true );
}

//---------------------------------------------------------
bool CDL_Galileo::_Get_Embeddings(CSG_Grids *pGrids, int First, int nDims, const CSG_String &Name, int Month, int Step)
{
	// attributes: the embedding dimension as Z, its name, and for monthly
	// embeddings the calendar month and time step of the whole collection
	CSG_Table Attributes;

	Attributes.Add_Field("Dimension", SG_DATATYPE_Int   );
	Attributes.Add_Field("Name"     , SG_DATATYPE_String);

	if( Step > 0 )
	{
		Attributes.Add_Field("Month", SG_DATATYPE_Int);
		Attributes.Add_Field("Step" , SG_DATATYPE_Int);
	}

	for(int d=0; d<nDims; d++)
	{
		CSG_Table_Record *pRecord = Attributes.Add_Record();

		pRecord->Set_Value(0, d + 1);
		pRecord->Set_Value(1, CSG_String::Format("E%03d", d + 1));

		if( Step > 0 )
		{
			pRecord->Set_Value(2, Month);
			pRecord->Set_Value(3, Step );
		}
	}

	if( !pGrids || !pGrids->Create(Get_System(), Attributes, 0, SG_DATATYPE_Float, true) || pGrids->Get_NZ() != nDims )
	{
		Error_Set(_TL("failed to create the embeddings' grid collection")); return( false );
	}

	pGrids->Set_Z_Name_Field(1);
	pGrids->Set_Name(Name);

	for(int d=0; d<nDims && Process_Get_Okay(); d++)
	{
		CSG_Grid *pGrid = pGrids->Get_Grid_Ptr(d);

		pGrid->Set_NoData_Value(-99999.);

		Get_Result(First + d, pGrid);
	}

	return( true );
}
