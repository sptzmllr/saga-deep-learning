// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  canopy_height.cpp                                   //
//                                                      //
//////////////////////////////////////////////////////////

#include "canopy_height.h"
#include "canopy_height_py.h"
#include "canopy_height_json.h"


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// packages, references and resources: canopy_height.json


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_Canopy_Height::CDL_Canopy_Height(void)
{
	Set_Name		(_TL("High Resolution Canopy Height"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Canopy height in metres from very high resolution RGB imagery with Meta's canopy height "
		"model, which is behind the global sub-metre canopy height maps of Meta and the World "
		"Resources Institute. A DINOv2 vision transformer (ViT-Huge), pretrained on about 18 million "
		"Maxar satellite images, is combined with a decoder trained on aerial lidar canopy heights "
		"in the United States.\n"
		"\n"
		"Models:\n"
		"- satellite: for satellite imagery of about 0.5 m like the Maxar images the model was "
		"trained on (compressed checkpoint, CPU).\n"
		"- aerial: decoder trained on aerial imagery, for orthophotos resampled to about 0.5 m. "
		"Uses Meta's normalization network, which matches the colours to Maxar imagery "
		"(compressed checkpoint, CPU).\n"
		"- satellite, full: the uncompressed satellite model (2.9 GB), meant for GPUs.\n"
		"\n"
		"The aerial normalization differs from the reference code in one point: it is one linear "
		"stretch for the whole grid instead of one per 256 x 256 tile, which avoids seams.\n"
		"\n"
		"Input is expected as 8 bit values, other data can be stretched linearly from a given range "
		"to 0 to 255. The model works on tiles of 256 x 256 cells, i.e. about 128 m at 0.5 m.\n"
		"\n"
		"The Python code is part of this tool. With 'uv' (recommended) a Python environment with "
		"PyTorch and torchvision is created automatically on the first run. The model code is "
		"downloaded from a fixed commit of the HighResCanopyHeight repository and checked against "
		"its checksums, the checkpoints (750 MB, the full model 2.9 GB) from Meta's Data for Good "
		"bucket. The model is large: expect minutes per square kilometre on a CPU.\n"
		"\n"
		"Licenses: torchvision (Python package) BSD-3-Clause."
	));

	Set_Model_Info(CH_JSON);   // references, resources

	Add_Dynamic_Description(Get_Resources_Description());

	//-----------------------------------------------------
	Parameters.Add_Grid("", "RED"  , _TL("Red"  ), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "GREEN", _TL("Green"), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "BLUE" , _TL("Blue" ), _TL(""), PARAMETER_INPUT);

	Parameters.Add_Grid("",
		"CHM"           , _TL("Canopy Height"),
		_TL("Canopy height in metres."),
		PARAMETER_OUTPUT, true, SG_DATATYPE_Float
	);

	//-----------------------------------------------------
	Parameters.Add_Node("", "MODEL", _TL("Model"), _TL(""));

	Parameters.Add_Choice("MODEL",
		"VERSION"       , _TL("Model"),
		_TL(""),
		CSG_String::Format("{satellite}%s|{aerial}%s|{satellite_full}%s",
			_TL("satellite"),
			_TL("aerial"),
			_TL("satellite, full (GPU)")
		), 0
	);

	Parameters.Add_Choice("MODEL",
		"NORMALIZATION" , _TL("Colour Normalization"),
		_TL("Matching the colours to Maxar imagery. 'automatic' uses the normalization network with the aerial model and none with the satellite models."),
		CSG_String::Format("{auto}%s|{none}%s|{aerial}%s",
			_TL("automatic"),
			_TL("none"),
			_TL("normalization network (aerial imagery)")
		), 0
	);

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

	Parameters.Add_Int("MODEL",
		"MARGIN"        , _TL("Tile Margin"),
		_TL("Cells cut from each side of the 256 x 256 tiles' predictions."),
		32, 0, true, 120, true
	);

	Parameters.Add_Int("MODEL",
		"BATCH_SIZE"    , _TL("Batch Size"),
		_TL("Tiles per inference step."),
		4, 1, true
	);

	//-----------------------------------------------------
	Add_Python_Parameters();
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
int CDL_Canopy_Height::On_Parameters_Enable(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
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
bool CDL_Canopy_Height::On_Execute(void)
{
	double Cellsize = Get_Cellsize();

	if( Cellsize < 0.25 || Cellsize > 1.5 )   // assumes metres, just a hint
	{
		Message_Fmt("\n%s: %g\n%s\n", _TL("Cell size"), Cellsize,
			_TL("The canopy height model was trained on imagery of about 0.5 m.")
		);
	}

	//-----------------------------------------------------
	std::vector<CSG_Grid *> Bands =
	{
		Parameters("RED"  )->asGrid(),
		Parameters("GREEN")->asGrid(),
		Parameters("BLUE" )->asGrid()
	};

	CSG_MetaData Params;

	Add_JSON( Params, "device"       , Get_Device()                                         );
	Add_JSON( Params, "model"        , Parameters("VERSION"      )->asChoice()->Get_Data() );
	Add_JSON( Params, "normalization", Parameters("NORMALIZATION")->asChoice()->Get_Data() );
	Add_JSON( Params, "margin"       , Parameters("MARGIN"       )->asInt()                );
	Add_JSON( Params, "batch_size"   , Parameters("BATCH_SIZE"   )->asInt()                );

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

	Add_Resources_JSON(Params);   // model code and checkpoints (url, sha256) from canopy_height.json

	if( !Run_Model(CH_Script, Get_Requirements(), Bands, Params, 1) )
	{
		return( false );
	}

	//-----------------------------------------------------
	CSG_Grid *pCHM = Parameters("CHM")->asGrid();

	pCHM->Set_Name(_TL("Canopy Height"));
	pCHM->Set_Unit(_TL("m"));

	Get_Result(0, pCHM);

	Free_Result();

	return( true );
}
