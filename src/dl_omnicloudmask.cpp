// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_omnicloudmask.cpp                                //
//                                                      //
//////////////////////////////////////////////////////////

#include "dl_omnicloudmask.h"
#include "dl_omnicloudmask_py.h"


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
#define OCM_PACKAGE         "omnicloudmask>=1.8"
#define OCM_PACKAGE_LEGACY  "omnicloudmask[legacy]>=1.8"   // model versions 1.0 - 3.0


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
		"Output classes: 0 = clear, 1 = thick cloud, 2 = thin cloud, 3 = cloud shadow.\n"
		"\n"
		"The Python code is part of this tool. With 'uv' (recommended) a Python environment with "
		"OmniCloudMask and PyTorch is created automatically on the first run, which needs an "
		"internet connection and can take a few minutes. The model weights are downloaded on the "
		"first run, too. Grid data are passed through pipes, no temporary files are written.\n"
		"\n"
		"Licenses: OmniCloudMask code and model weights MIT."
	));

	Add_Reference("https://github.com/DPIRD-DMA/OmniCloudMask", SG_T("OmniCloudMask on GitHub"));
	Add_Reference("https://omnicloudmask.readthedocs.io"     , SG_T("OmniCloudMask Documentation"));
	Add_Reference("https://docs.astral.sh/uv/"                , SG_T("uv Python package manager"));

	//-----------------------------------------------------
	Parameters.Add_Grid("", "RED"  , _TL("Red"          ), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "GREEN", _TL("Green"        ), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "NIR"  , _TL("Near Infrared"), _TL(""), PARAMETER_INPUT);

	Parameters.Add_Grid("",
		"CLASSES"       , _TL("Cloud Mask"),
		_TL("0 = clear, 1 = thick cloud, 2 = thin cloud, 3 = cloud shadow"),
		PARAMETER_OUTPUT, true, SG_DATATYPE_Byte
	);

	Parameters.Add_Bool("",
		"CONFIDENCE"    , _TL("Class Probabilities"),
		_TL("Also output the probability of each class."),
		false
	);

	Parameters.Add_Grid_List("CONFIDENCE",
		"PROBABILITIES" , _TL("Probabilities"),
		_TL(""),
		PARAMETER_OUTPUT_OPTIONAL
	);

	//-----------------------------------------------------
	Parameters.Add_Node("", "MODEL", _TL("Model"), _TL(""));

	Parameters.Add_Choice("MODEL",
		"VERSION"       , _TL("Model Version"),
		_TL("Versions before 4.0 need the 'legacy' extra, which is installed automatically with uv."),
		CSG_String::Format("%s|4.0|3.0|2.0|1.0", _TL("latest")), 0
	);

	Parameters.Add_Choice("MODEL",
		"DTYPE"         , _TL("Precision"),
		_TL("bfloat16 is faster and needs less memory on recent GPUs."),
		"float32|float16|bfloat16", 0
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
int CDL_OmniCloudMask::On_Parameters_Enable(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
{
	if( pParameter->Cmp_Identifier("CONFIDENCE") )
	{
		pParameters->Set_Enabled("PROBABILITIES", pParameter->asBool());
	}

	return( CDL_Tool_Base::On_Parameters_Enable(pParameters, pParameter) );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
bool CDL_OmniCloudMask::On_Execute(void)
{
	bool bConfidence = Parameters("CONFIDENCE")->asBool();

	double Cellsize = Get_Cellsize();

	if( Cellsize < 5. || Cellsize > 50. )   // assumes metres, just a hint
	{
		Message_Fmt("\n%s: %g\n%s\n", _TL("Cell size"), Cellsize,
			_TL("OmniCloudMask is meant for cell sizes from 10 to 50 m (5 m with model version 3 or newer). Finer data should be resampled to 10 m.")
		);
	}

	//-----------------------------------------------------
	int Version = Parameters("VERSION")->asInt();   // 0 = latest, 1 = 4.0, 2 = 3.0, 3 = 2.0, 4 = 1.0

	const char *DTypes[] = { "fp32", "fp16", "bf16" };
	const char *Models[] = { "null", "4.0", "3.0", "2.0", "1.0" };

	std::string Params = std::string("{")
		+  "\"device\": "         + Get_Device_JSON()
		+ ", \"dtype\": \""       + DTypes[Parameters("DTYPE")->asInt()] + "\""
		+ ", \"model_version\": " + Models[Version]
		+ ", \"patch_size\": "    + std::to_string(Parameters("PATCH_SIZE"   )->asInt())
		+ ", \"patch_overlap\": " + std::to_string(Parameters("PATCH_OVERLAP")->asInt())
		+ ", \"batch_size\": "    + std::to_string(Parameters("BATCH_SIZE"   )->asInt())
		+ ", \"confidence\": "    + (bConfidence ? "true" : "false")
		+ "}";

	std::vector<CSG_Grid *> Bands =
	{
		Parameters("RED"  )->asGrid(),
		Parameters("GREEN")->asGrid(),
		Parameters("NIR"  )->asGrid()
	};

	if( !Run_Model(DL_OCM_Script, { Version >= 2 ? OCM_PACKAGE_LEGACY : OCM_PACKAGE }, Bands, Params, bConfidence ? 5 : 1) )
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

	if( bConfidence )
	{
		CSG_Parameter_Grid_List *pProbabilities = Parameters("PROBABILITIES")->asGridList();

		pProbabilities->Del_Items();

		for(int b=1; b<m_Header.nBands; b++)
		{
			CSG_Grid *pGrid = SG_Create_Grid(Get_System(), SG_DATATYPE_Float);

			pGrid->Set_Name(Get_Result_Name(b, CSG_String::Format("%s %d", _TL("Class"), b - 1)));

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
void CDL_OmniCloudMask::_Set_Classes_LUT(CSG_Grid *pClasses)
{
	CSG_Parameter *pLUT = DataObject_Get_Parameter(pClasses, "LUT");

	if( !pLUT || !pLUT->asTable() )
	{
		return;
	}

	struct { int Value; CSG_String Name; long Color; } Classes[4] =
	{
		{ 0, _TL("Clear"       ), SG_GET_RGB( 60, 160,  60) },
		{ 1, _TL("Thick Cloud" ), SG_GET_RGB(255, 255, 255) },
		{ 2, _TL("Thin Cloud"  ), SG_GET_RGB(170, 200, 255) },
		{ 3, _TL("Cloud Shadow"), SG_GET_RGB( 60,  60,  60) }
	};

	CSG_Table &LUT = *pLUT->asTable(); LUT.Del_Records();

	for(int i=0; i<4; i++)
	{
		CSG_Table_Record &Class = *LUT.Add_Record();

		Class.Set_Value(0, Classes[i].Color);   // color
		Class.Set_Value(1, Classes[i].Name );   // name
		Class.Set_Value(2, ""              );   // description
		Class.Set_Value(3, Classes[i].Value);   // minimum
		Class.Set_Value(4, Classes[i].Value);   // maximum
	}

	DataObject_Set_Parameter(pClasses, pLUT);
	DataObject_Set_Parameter(pClasses, "COLORS_TYPE", 1);   // classified
}
