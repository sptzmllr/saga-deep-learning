// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_flair.cpp                                        //
//                                                      //
//////////////////////////////////////////////////////////

#include "dl_flair.h"
#include "dl_flair_py.h"

#include <cmath>


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// timm, torchvision and huggingface_hub come with segmentation-models-pytorch
#define FLAIR_PACKAGES      { "segmentation-models-pytorch>=0.5", "huggingface_hub" }


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_FLAIR::CDL_FLAIR(void)
{
	Set_Name		(_TL("FLAIR Land Cover"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Land cover classification of very high resolution aerial imagery with the FLAIR models of "
		"the French National Institute of Geographic and Forest Information (IGN). The models are "
		"U-Nets with a ResNet-34 encoder, trained on 0.2 m orthophotos (BD ORTHO) of metropolitan "
		"France with red, green, blue and near infrared. They were trained without scale augmentation, "
		"so other cell sizes than 0.2 m may give poor results, and other sensors or landscapes may "
		"need domain adaptation.\n"
		"\n"
		"Classes: 1 building, 2 pervious surface, 3 impervious surface, 4 bare soil, 5 water, "
		"6 coniferous, 7 deciduous, 8 brushwood, 9 vineyard, 10 herbaceous vegetation, "
		"11 agricultural land, 12 plowed land, 13 swimming pool, 14 snow, 18 greenhouse.\n"
		"\n"
		"Input is expected as 8 bit values (0 to 255) like the orthophotos the models were trained on. "
		"Other data can be stretched linearly from a given range to 0 to 255.\n"
		"\n"
		"The Python code is part of this tool. With 'uv' (recommended) a Python environment with "
		"PyTorch and segmentation-models-pytorch is created automatically on the first run, the model "
		"weights are downloaded from Hugging Face on the first run, too.\n"
		"\n"
		"Licenses: FLAIR model weights Etalab 2.0, segmentation-models-pytorch MIT."
	));

	Add_Reference("Garioud, A., Gonthier, N., Landrieu, L., De Wit, A., Valette, M., Poupee, M., Giordano, S., Wattrelos, B.", "2023",
		"FLAIR: a Country-Scale Land Cover Semantic Segmentation Dataset From Multi-Source Optical Imagery",
		"Advances in Neural Information Processing Systems (NeurIPS) 2023.",
		SG_T("https://arxiv.org/abs/2310.13336"), SG_T("arXiv")
	);

	Add_Reference("https://github.com/IGNF/FLAIR-1"                              , SG_T("FLAIR-1 on GitHub"));
	Add_Reference("https://huggingface.co/IGNF/FLAIR-INC_rgbi_15cl_resnet34-unet", SG_T("Model card (RGBI)"));

	//-----------------------------------------------------
	Parameters.Add_Grid("", "RED"  , _TL("Red"          ), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "GREEN", _TL("Green"        ), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "BLUE" , _TL("Blue"         ), _TL(""), PARAMETER_INPUT);
	Parameters.Add_Grid("", "NIR"  , _TL("Near Infrared"), _TL("Needed by the RGBI model."), PARAMETER_INPUT);   // disabled for RGB, see On_Parameters_Enable()

	Parameters.Add_Grid("",
		"CLASSES"       , _TL("Land Cover"),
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

	Parameters.Add_Choice("MODEL",
		"VERSION"       , _TL("Model"),
		_TL(""),
		CSG_String::Format("%s|%s",
			_TL("RGBI (red, green, blue, near infrared)"),
			_TL("RGB (red, green, blue)")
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
		_TL("Cells cut from each side of the 512 x 512 tiles' predictions, the tiles overlap by twice this."),
		128, 0, true, 255, true
	);

	Parameters.Add_Int("MODEL",
		"BATCH_SIZE"    , _TL("Batch Size"),
		_TL("Tiles per inference step."),
		4, 1, true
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
int CDL_FLAIR::On_Parameters_Enable(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
{
	if( pParameter->Cmp_Identifier("SCALING") )
	{
		pParameters->Set_Enabled("RANGE", pParameter->asInt() == 1);
	}

	if( pParameter->Cmp_Identifier("VERSION") )
	{
		pParameters->Set_Enabled("NIR", pParameter->asInt() == 0);
	}

	return( CDL_Tool_Base::On_Parameters_Enable(pParameters, pParameter) );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
bool CDL_FLAIR::On_Execute(void)
{
	bool bRGBI = Parameters("VERSION")->asInt() == 0;

	std::vector<CSG_Grid *> Bands =
	{
		Parameters("RED"  )->asGrid(),
		Parameters("GREEN")->asGrid(),
		Parameters("BLUE" )->asGrid()
	};

	if( bRGBI )
	{
		if( !Parameters("NIR")->asGrid() )
		{
			Error_Set(_TL("The RGBI model needs a near infrared band.")); return( false );
		}

		Bands.push_back(Parameters("NIR")->asGrid());
	}

	double Cellsize = Get_Cellsize();

	if( std::fabs(Cellsize - 0.2) > 0.05 )   // assumes metres, just a hint
	{
		Message_Fmt("\n%s: %g\n%s\n", _TL("Cell size"), Cellsize,
			_TL("The FLAIR models were trained on 0.2 m imagery without scale augmentation, other cell sizes may give poor results.")
		);
	}

	//-----------------------------------------------------
	std::string Min = "null", Max = "null";

	if( Parameters("SCALING")->asInt() == 1 )
	{
		Min = to_JSON(Parameters("RANGE")->asRange()->Get_Min());
		Max = to_JSON(Parameters("RANGE")->asRange()->Get_Max());
	}

	std::string Params = std::string("{")
		+  "\"device\": "     + Get_Device_JSON()
		+ ", \"model\": "     + (bRGBI ? "\"rgbi\"" : "\"rgb\"")
		+ ", \"min\": "       + Min
		+ ", \"max\": "       + Max
		+ ", \"margin\": "    + std::to_string(Parameters("MARGIN"    )->asInt())
		+ ", \"batch_size\": "+ std::to_string(Parameters("BATCH_SIZE")->asInt())
		+ ", \"half\": "      + (Parameters("HALF")->asBool() ? "true" : "false")
		+ "}";

	if( !Run_Model(DL_FLAIR_Script, FLAIR_PACKAGES, Bands, Params, 2) )
	{
		return( false );
	}

	//-----------------------------------------------------
	CSG_Grid *pClasses = Parameters("CLASSES")->asGrid();

	pClasses->Set_Name(_TL("FLAIR Land Cover"));
	pClasses->Set_NoData_Value(0.);

	Get_Result(0, pClasses);

	_Set_Classes_LUT(pClasses);

	CSG_Grid *pConfidence = Parameters("CONFIDENCE")->asGrid();

	if( pConfidence )
	{
		pConfidence->Set_Name(_TL("FLAIR Confidence"));

		Get_Result(1, pConfidence);
	}

	Free_Result();

	return( true );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// colours of the FLAIR dataset legend (taken from memory of
// the FLAIR-1 README, check against the original if it matters)
void CDL_FLAIR::_Set_Classes_LUT(CSG_Grid *pClasses)
{
	CSG_Parameter *pLUT = DataObject_Get_Parameter(pClasses, "LUT");

	if( !pLUT || !pLUT->asTable() )
	{
		return;
	}

	struct { int Value; CSG_String Name; long Color; } Classes[15] =
	{
		{  1, _TL("Building"            ), SG_GET_RGB(219,  14, 154) },
		{  2, _TL("Pervious Surface"    ), SG_GET_RGB(147, 142, 123) },
		{  3, _TL("Impervious Surface"  ), SG_GET_RGB(248,  12,   0) },
		{  4, _TL("Bare Soil"           ), SG_GET_RGB(169, 113,   1) },
		{  5, _TL("Water"               ), SG_GET_RGB( 21,  83, 174) },
		{  6, _TL("Coniferous"          ), SG_GET_RGB( 25,  74,  38) },
		{  7, _TL("Deciduous"           ), SG_GET_RGB( 70, 228, 131) },
		{  8, _TL("Brushwood"           ), SG_GET_RGB(243, 166,  13) },
		{  9, _TL("Vineyard"            ), SG_GET_RGB(102,   0, 130) },
		{ 10, _TL("Herbaceous Vegetation"), SG_GET_RGB( 85, 255,   0) },
		{ 11, _TL("Agricultural Land"   ), SG_GET_RGB(255, 243,  13) },
		{ 12, _TL("Plowed Land"         ), SG_GET_RGB(228, 223, 124) },
		{ 13, _TL("Swimming Pool"       ), SG_GET_RGB( 61, 230, 235) },
		{ 14, _TL("Snow"                ), SG_GET_RGB(255, 255, 255) },
		{ 18, _TL("Greenhouse"          ), SG_GET_RGB(153, 153, 255) }
	};

	CSG_Table &LUT = *pLUT->asTable(); LUT.Del_Records();

	for(int i=0; i<15; i++)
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
