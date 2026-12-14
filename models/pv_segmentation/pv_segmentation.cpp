// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  pv_segmentation.cpp                                 //
//                                                      //
//////////////////////////////////////////////////////////

#include "pv_segmentation.h"
#include "pv_segmentation_py.h"
#include "pv_segmentation_json.h"


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// packages, references, resources and classes: pv_segmentation.json


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_PV_Segmentation::CDL_PV_Segmentation(void)
{
	Set_Name		(_TL("PV Systems"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Segmentation of solar photovoltaic (PV) systems in RGB imagery with the multi-resolution "
		"model of Kleebauer et al. (2023), a DeepLabV3 network with a ResNet-101 backbone. It was "
		"trained on drone, aerial and satellite imagery from Germany, France and China at 0.1, 0.2, "
		"0.3, 0.8, 1.6 and 3.2 m, so it can be applied to imagery of all these resolutions "
		"(weakest at 3.2 m). Both ground mounted and rooftop systems are found.\n"
		"\n"
		"The output is a mask of PV cells and optionally the model's probability. To get the single "
		"systems as polygons, vectorize the mask, e.g. with 'Vectorizing Grid Classes'.\n"
		"\n"
		"The imagery is processed in windows of 256 x 256 cells (the training size) that overlap; "
		"the probabilities of overlapping windows are blended. Input is expected as 8 bit values, "
		"other data can be stretched linearly from a given range to 0 to 255.\n"
		"\n"
		"The model weights are published as a pickled PyTorch model. They are loaded with PyTorch's "
		"safe loader all the same, allowing only the classes a DeepLabV3 model consists of.\n"
		"\n"
		"The Python code is part of this tool. With 'uv' (recommended) a Python environment with "
		"PyTorch and torchvision is created automatically on the first run, the model weights are "
		"downloaded from Zenodo on the first run, too, and checked against their checksum on every run.\n"
		"\n"
		"Licenses: model weights CC BY 4.0, torchvision (Python package) BSD-3-Clause."
	));

	Set_Model_Info(PV_JSON);   // references, resources, classes

	Add_Dynamic_Description(Get_Classes_Description  ());
	Add_Dynamic_Description(Get_Resources_Description());

	//-----------------------------------------------------
	Parameters.Add_Grid("", "RED"  , _TL("Red"  ), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "GREEN", _TL("Green"), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "BLUE" , _TL("Blue" ), _TL(""), PARAMETER_INPUT);

	Parameters.Add_Grid("",
		"PV"            , _TL("PV Systems"),
		_TL("1 = PV system, 0 = none."),
		PARAMETER_OUTPUT, true, SG_DATATYPE_Byte
	);

	Parameters.Add_Grid("",
		"PROBABILITY"   , _TL("PV Probability"),
		_TL("The model's probability of a PV system, 0 to 1."),
		PARAMETER_OUTPUT_OPTIONAL, true, SG_DATATYPE_Float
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
		"THRESHOLD"     , _TL("Threshold"),
		_TL("Probability from which a cell is taken as PV system. The authors use 0.5."),
		0.5, 0., true, 1., true
	);

	Parameters.Add_Int("MODEL",
		"PATCH_SIZE"    , _TL("Window Size"),
		_TL("Cells. The model was trained on 256 x 256 cells."),
		256, 64, true
	);

	Parameters.Add_Double("MODEL",
		"PATCH_OVERLAP" , _TL("Window Overlap"),
		_TL("Fraction of the window size."),
		0.25, 0., true, 0.5, true
	);

	Parameters.Add_Int("MODEL",
		"BATCH_SIZE"    , _TL("Batch Size"),
		_TL("Windows per inference step."),
		8, 1, true
	);

	//-----------------------------------------------------
	Add_Python_Parameters();
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
int CDL_PV_Segmentation::On_Parameters_Enable(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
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
bool CDL_PV_Segmentation::On_Execute(void)
{
	double Cellsize = Get_Cellsize();

	if( Cellsize < 0.05 || Cellsize > 4. )   // assumes metres, just a hint
	{
		Message_Fmt("\n%s: %g\n%s\n", _TL("Cell size"), Cellsize,
			_TL("The model was trained on imagery of 0.1 to 3.2 m.")
		);
	}

	//-----------------------------------------------------
	std::vector<CSG_Grid *> Bands =
	{
		Parameters("RED"  )->asGrid(),
		Parameters("GREEN")->asGrid(),
		Parameters("BLUE" )->asGrid()
	};

	CSG_Grid *pProbability = Parameters("PROBABILITY")->asGrid();

	CSG_MetaData Params;

	Add_JSON( Params, "device"       , Get_Device()                           );
	Add_JSON( Params, "threshold"    , Parameters("THRESHOLD"    )->asDouble() );
	Add_JSON( Params, "patch_size"   , Parameters("PATCH_SIZE"   )->asInt   () );
	Add_JSON( Params, "patch_overlap", Parameters("PATCH_OVERLAP")->asDouble() );
	Add_JSON( Params, "batch_size"   , Parameters("BATCH_SIZE"   )->asInt   () );
	Add_JSON( Params, "probability"  , pProbability != NULL                    );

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

	Add_Resources_JSON(Params);   // weights (url, sha256) from pv_segmentation.json

	if( !Run_Model(PV_Script, Get_Requirements(), Bands, Params, pProbability ? 2 : 1) )
	{
		return( false );
	}

	//-----------------------------------------------------
	CSG_Grid *pPV = Parameters("PV")->asGrid();

	pPV->Set_Name(_TL("PV Systems"));
	pPV->Set_NoData_Value(255.);

	Get_Result(0, pPV);

	CSG_Table *pLUT = DataObject_Get_Classification(pPV);

	if( pLUT )
	{
		CSG_Table LUT = Get_Classes_LUT(); pLUT->Assign(&LUT);

		DataObject_Set_Classification(pPV, pLUT);
	}

	if( pProbability )
	{
		pProbability->Set_Name(_TL("PV Probability"));

		Get_Result(1, pProbability);
	}

	Free_Result();

	return( true );
}
