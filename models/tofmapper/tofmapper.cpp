// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_tofmapper.cpp                                    //
//                                                      //
//////////////////////////////////////////////////////////

#include "tofmapper.h"
#include "tofmapper_py.h"
#include "tofmapper_json.h"


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// what FTUNetFormer.py imports, numpy also for the inference
// packages, references, classes and resources: tofmapper.json


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_TOFMapper::CDL_TOFMapper(void)
{
	Set_Name		(_TL("TOFMapper"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Trees outside forest (TOF) from high resolution aerial RGB imagery with the FT-UNetFormer "
		"model of TOFMapper (Osnabrueck University), trained on orthophotos of four agricultural "
		"landscapes in Germany.\n"
		"\n"
		"Model weights: download the trained FT-UNetFormer checkpoint (.ckpt) from the link given in "
		"the TOFMapper README and select it here. Lightning checkpoints may not open with the safe "
		"loader, then enable 'Trust Checkpoint' for a file from a source you trust.\n"
		"\n"
		"Input is expected as 8 bit values like the orthophotos the model was trained on, other data "
		"can be stretched linearly from a given range to 0 to 255.\n"
		"\n"
		"The model architecture is not part of SAGA: on the first run the tool downloads "
		"geoseg/models/FTUNetFormer.py from a fixed commit of the TOFMapper repository, checks it "
		"against its checksum and caches it. "
		"With 'uv' (recommended) a Python environment with PyTorch, timm and einops is created "
		"automatically on the first run.\n"
		"\n"
		"Licenses: timm (Python package) Apache 2.0, einops (Python package) MIT."
	));

	Set_Model_Info(TOF_JSON);   // references, classes, resources

	Add_Dynamic_Description(Get_Classes_Description  ());
	Add_Dynamic_Description(Get_Resources_Description());

	//-----------------------------------------------------
	Parameters.Add_Grid("", "RED"  , _TL("Red"  ), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "GREEN", _TL("Green"), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "BLUE" , _TL("Blue" ), _TL(""), PARAMETER_INPUT);

	Parameters.Add_Grid("",
		"CLASSES"       , _TL("Trees Outside Forest"),
		_TL(""),
		PARAMETER_OUTPUT, true, SG_DATATYPE_Byte
	);

	Parameters.Add_Grid("",
		"CONFIDENCE"    , _TL("Confidence"),
		_TL("Probability of the predicted class."),
		PARAMETER_OUTPUT_OPTIONAL, true, SG_DATATYPE_Float
	);

	//-----------------------------------------------------
	Parameters.Add_Node("", "MODEL", _TL("Model"), _TL(""));

	Parameters.Add_FilePath("MODEL",
		"WEIGHTS"       , _TL("Model Weights"),
		_TL("The trained FT-UNetFormer checkpoint (.ckpt)."),
		CSG_String::Format("%s (*.ckpt, *.pth, *.pt)|*.ckpt;*.pth;*.pt|%s|*.*", _TL("PyTorch Checkpoints"), _TL("All Files"))
	);

	Parameters.Add_Bool("MODEL",
		"TRUSTED"       , _TL("Trust Checkpoint"),
		_TL("Allow loading a checkpoint that the safe loader refuses. Unpickling can run code, so only for files from a source you trust."),
		false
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
		_TL("Cells cut from each side of the 1024 x 1024 tiles' predictions. The reference keeps 70 % of a tile, i.e. a margin of 154."),
		154, 0, true, 511, true
	);

	Parameters.Add_Int("MODEL",
		"BATCH_SIZE"    , _TL("Batch Size"),
		_TL("Tiles per inference step."),
		1, 1, true
	);

	Parameters.Add_Bool("MODEL",
		"HALF"          , _TL("Half Precision"),
		_TL("Faster and less memory on NVIDIA GPUs, ignored otherwise."),
		false
	);

	//-----------------------------------------------------
	Add_Python_Parameters();
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
int CDL_TOFMapper::On_Parameters_Enable(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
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
bool CDL_TOFMapper::On_Execute(void)
{
	CSG_String Weights = Parameters("WEIGHTS")->asString();

	if( !SG_File_Exists(Weights) )
	{
		Error_Set(_TL("Select the model weights (TOFMapper FT-UNetFormer checkpoint).")); return( false );
	}

	std::vector<CSG_Grid *> Bands =
	{
		Parameters("RED"  )->asGrid(),
		Parameters("GREEN")->asGrid(),
		Parameters("BLUE" )->asGrid()
	};

	//-----------------------------------------------------
	CSG_MetaData Params;

	Add_JSON( Params, "device"    , Get_Device()                         );
	Add_JSON( Params, "weights"   , Weights                              );
	Add_JSON( Params, "trusted"   , Parameters("TRUSTED"   )->asBool()  );
	Add_JSON( Params, "margin"    , Parameters("MARGIN"    )->asInt()   );
	Add_JSON( Params, "batch_size", Parameters("BATCH_SIZE")->asInt()   );
	Add_JSON( Params, "half"      , Parameters("HALF"      )->asBool()  );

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

	Add_Resources_JSON(Params);   // model code (url, sha256) from tofmapper.json

	if( !Run_Model(TOFMapper_Script, Get_Requirements(), Bands, Params, 2) )
	{
		return( false );
	}

	//-----------------------------------------------------
	CSG_Grid *pClasses = Parameters("CLASSES")->asGrid();

	pClasses->Set_Name(_TL("Trees Outside Forest"));
	pClasses->Set_NoData_Value(255.);   // 0 is a class (background)

	Get_Result(0, pClasses);

	_Set_Classes_LUT(pClasses);

	CSG_Grid *pConfidence = Parameters("CONFIDENCE")->asGrid();

	if( pConfidence )
	{
		pConfidence->Set_Name(_TL("TOF Confidence"));

		Get_Result(1, pConfidence);
	}

	Free_Result();

	return( true );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// classes and colours (TOFMapper's PALETTE, geoseg/datasets/tof_dataset.py) from tofmapper.json
void CDL_TOFMapper::_Set_Classes_LUT(CSG_Grid *pClasses)
{
	CSG_Parameter *pLUT = DataObject_Get_Parameter(pClasses, "LUT");

	if( !pLUT || !pLUT->asTable() )
	{
		return;
	}

	CSG_Table Classes = Get_Classes_LUT();   // from tofmapper.json

	CSG_Table &LUT = *pLUT->asTable(); LUT.Del_Records();

	for(int i=0; i<(int)Classes.Get_Count(); i++)
	{
		LUT.Add_Record(Classes.Get_Record(i));
	}

	DataObject_Set_Parameter(pClasses, pLUT);
	DataObject_Set_Parameter(pClasses, "COLORS_TYPE", 1);   // classified
}
