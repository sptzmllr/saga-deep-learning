// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_omnicloudmask.cpp                                //
//                                                      //
//////////////////////////////////////////////////////////

#include "omnicloudmask.h"
#include "omnicloudmask_py.h"
#include "omnicloudmask_json.h"


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// packages, references, classes and resources: omnicloudmask.json


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_OmniCloudMask::CDL_OmniCloudMask(void)
{
	Set_Name		(_TL("OmniCloudMask"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Cloud and cloud shadow detection with OmniCloudMask, a sensor agnostic deep learning "
		"model that needs only the red, green and near infrared bands. It is meant for cell "
		"sizes from 10 to 50 m (down to 5 m with recent model versions), finer data should be "
		"resampled to 10 m first. Known to work with Sentinel-2, Landsat, PlanetScope and Maxar.\n"
		"\n"
		"The Python code is part of this tool. With 'uv' (recommended) a Python environment with "
		"OmniCloudMask and PyTorch is created automatically on the first run, which needs an "
		"internet connection and can take a few minutes. The model weights are downloaded on the "
		"first run, too. Grid data are passed through pipes, no temporary files are written.\n"
		"\n"
		"Licenses: OmniCloudMask (Python package) MIT."
	));

	Set_Model_Info(OCM_JSON);   // references, classes, resources

	Add_Dynamic_Description(Get_Classes_Description  ());
	Add_Dynamic_Description(Get_Resources_Description());


	//-----------------------------------------------------
	Parameters.Add_Grid("", "RED"  , _TL("Red"          ), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "GREEN", _TL("Green"        ), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "NIR"  , _TL("Near Infrared"), _TL(""), PARAMETER_INPUT);

	Parameters.Add_Grid("",
		"CLASSES"       , _TL("Cloud Mask"),
		_TL("0 = clear, 1 = thick cloud, 2 = thin cloud, 3 = cloud shadow"),
		PARAMETER_OUTPUT, true, SG_DATATYPE_Byte
	);

	Parameters.Add_Grids("",
		"PROBABILITIES" , _TL("Class Probabilities"),
		_TL("Probability of each class, one grid per class, with the class value and name as attributes."),
		PARAMETER_OUTPUT_OPTIONAL
	);

	//-----------------------------------------------------
	Parameters.Add_Node("", "MODEL", _TL("Model"), _TL(""));

	Parameters.Add_Choice("MODEL",
		"VERSION"       , _TL("Model Version"),
		_TL("Versions before 4.0 need the 'legacy' extra, which is installed automatically with uv."),
		// new versions are appended, so that the index of a choice stays the same (saga_cmd, tool chains)
		CSG_String::Format("{}%s|{1.0}1.0|{2.0}2.0|{3.0}3.0|{4.0}4.0", _TL("latest")), 0
	);

	Parameters.Add_Choice("MODEL",
		"DTYPE"         , _TL("Precision"),
		_TL("bfloat16 is faster and needs less memory on recent GPUs."),
		"{fp32}float32|{fp16}float16|{bf16}bfloat16", 0
	);

	Parameters.Add_Int("MODEL", "PATCH_SIZE"   , _TL("Patch Size"   ), _TL("Cells, edge length of the patches the grid is processed in."), 1000, 32, true);
	Parameters.Add_Int("MODEL", "PATCH_OVERLAP", _TL("Patch Overlap"), _TL("Cells."                                                      ),  300,  0, true);
	Parameters.Add_Int("MODEL", "BATCH_SIZE"   , _TL("Batch Size"   ), _TL("Patches per inference step. Increase with enough GPU memory."),    1,  1, true);

	//-----------------------------------------------------
	Add_Python_Parameters();
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
bool CDL_OmniCloudMask::On_Execute(void)
{
	double Cellsize = Get_Cellsize();

	if( Cellsize < 5. || Cellsize > 50. )   // assumes metres, just a hint
	{
		Message_Fmt("\n%s: %g\n%s\n", _TL("Cell size"), Cellsize,
			_TL("OmniCloudMask is meant for cell sizes from 10 to 50 m (5 m with model version 3 or newer). Finer data should be resampled to 10 m.")
		);
	}

	//-----------------------------------------------------
	CSG_Grids *pProbabilities = Parameters("PROBABILITIES")->asGrids();   // optional, requested if not NULL

	bool bConfidence = pProbabilities != NULL;
	CSG_MetaData Params;

	Add_JSON( Params, "device"		 , Get_Device()										   );
	Add_JSON( Params, "dtype"		 , Parameters("DTYPE"		 )->asChoice()->Get_Data() );
	Add_JSON( Params, "model_version", Parameters("VERSION"		 )->asChoice()->Get_Data() );
	Add_JSON( Params, "patch_size"	 , Parameters("PATCH_SIZE"	 )->asInt()				   );
	Add_JSON( Params, "patch_overlap", Parameters("PATCH_OVERLAP")->asInt()				   );
	Add_JSON( Params, "batch_size"	 , Parameters("BATCH_SIZE"	 )->asInt()				   );
	Add_JSON( Params, "confidence"	 , bConfidence 										   );
	
	std::vector<CSG_Grid *> Bands =
	{
		Parameters("RED"  )->asGrid(),
		Parameters("GREEN")->asGrid(),
		Parameters("NIR"  )->asGrid()
	};

	// versions before 4.0 need the 'legacy' extra, see "variants" in omnicloudmask.json
	if( !Run_Model(OCM_Script, Get_Requirements(Parameters("VERSION")->asChoice()->Get_Data()), Bands, Params, bConfidence ? 5 : 1) )
	{
		return( false );
	}

	//-----------------------------------------------------
	// band 0: classes, bands 1-4 (optional): class probabilities
	CSG_Grid *pClasses = Parameters("CLASSES")->asGrid();

	pClasses->Set_Name(_TL("Cloud Mask"));

	pClasses->Set_NoData_Value(255);
	Get_Result(0, pClasses);
	_Set_Classes_LUT(pClasses);
	pClasses->Set_NoData_Value(255);

	if( bConfidence && !_Get_Probabilities(pProbabilities) )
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
// bands 1-4 of the result: one grid per class, attributes
// are the class value (as Z) and the class name
bool CDL_OmniCloudMask::_Get_Probabilities(CSG_Grids *pProbabilities)
{
	CSG_Table Attributes;

	Attributes.Add_Field("Value", SG_DATATYPE_Int   );
	Attributes.Add_Field("Name" , SG_DATATYPE_String);

	for(int b=1; b<m_Header.nBands; b++)
	{
		CSG_Table_Record *pRecord = Attributes.Add_Record();

		pRecord->Set_Value(0, b - 1);
		pRecord->Set_Value(1, Get_Result_Name(b, CSG_String::Format("%s %d", _TL("Class"), b - 1)));
	}

	if( !pProbabilities->Create(Get_System(), Attributes, 0, SG_DATATYPE_Float, true) || pProbabilities->Get_NZ() != m_Header.nBands - 1 )
	{
		Error_Set(_TL("failed to create the grid collection of class probabilities")); return( false );
	}

	pProbabilities->Set_Z_Name_Field(1);
	pProbabilities->Set_Name(_TL("Class Probabilities"));

	for(int b=1; b<m_Header.nBands && Process_Get_Okay(); b++)
	{
		Get_Result(b, pProbabilities->Get_Grid_Ptr(b - 1));
	}

	return( true );
}

//---------------------------------------------------------
void CDL_OmniCloudMask::_Set_Classes_LUT(CSG_Grid *pClasses)
{

	CSG_Table *pLUT = DataObject_Get_Classification(pClasses);

	if( pLUT )
	{
		CSG_Table LUT = Get_Classes_LUT();
		pLUT->Assign(&LUT);
		DataObject_Set_Classification(pClasses, pLUT);

	}
}
