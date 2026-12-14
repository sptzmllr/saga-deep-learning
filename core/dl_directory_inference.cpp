// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_directory_inference.cpp                          //
//                                                      //
//////////////////////////////////////////////////////////

#include "dl_directory_inference.h"


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// Model tools have IDs from 11 on, see TLB_Interface.cpp.
#define DI_FIRST_MODEL_ID   11


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_Directory_Inference::CDL_Directory_Inference(void)
{
	m_pTool = NULL; m_bSingle = true;

	Set_Name		(_TL("Directory Inference"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Runs one of the model tools of this library on every scene found in a directory and saves "
		"the results.\n"
		"\n"
		"Scenes are found by file name patterns, one per input grid of the model tool. A pattern "
		"applies to the file name without extension and contains one '*': the part of the name it "
		"stands for identifies the scene. Example for Sentinel-2 bands:\n"
		"\n"
		"<tt>T32UNE_20240625_B04.jp2</tt> with the pattern <tt>*_B04</tt> belongs to the scene "
		"<tt>T32UNE_20240625</tt>.\n"
		"\n"
		"A scene is processed if a file is found for every input grid. Only files with the given "
		"extension are considered, so side car files (e.g. .aux.xml) and metadata are ignored. "
		"With multi band rasters one pattern selects the files and each input grid gets its band "
		"number.\n"
		"\n"
		"Results are named after the scene and the output, e.g. "
		"<tt>T32UNE_20240625_Land_Cover.tif</tt>. The output extension decides the format: "
		"'sg-grd-z' or 'sg-grd' for SAGA grids, 'tif' for GeoTIFF."
	));

	//-----------------------------------------------------
	Parameters.Add_Choice("",
		"TOOL"          , _TL("Tool"),
		_TL(""),
		""
	);

	Parameters.Add_Parameters("TOOL",
		"TOOL_PARAMETERS", _TL("Model Settings"),
		_TL("Parameters of the selected tool, with file name patterns or band numbers for its input grids.")
	);

	//-----------------------------------------------------
	Parameters.Add_Node("", "INPUT", _TL("Input"), _TL(""));

	Parameters.Add_Choice("INPUT",
		"INPUT_TYPE"    , _TL("Input Files"),
		_TL(""),
		CSG_String::Format("%s|%s",
			_TL("single band rasters"),
			_TL("multi band raster")
		), 0
	);

	Parameters.Add_String("INPUT_TYPE",
		"PATTERN"       , _TL("File Name Pattern"),
		_TL("Multi band rasters: pattern of the file names without extension, '*' stands for the scene."),
		"*"
	);

	Parameters.Add_FilePath("INPUT",
		"DIRECTORY"     , _TL("Directory"),
		_TL(""),
		NULL, NULL, false, true
	);

	Parameters.Add_Bool("",
		"RECURSIVE"     , _TL("Recursive"),
		_TL("Also search the subdirectories."),
		false
	);

	Parameters.Add_String("INPUT",
		"EXTENSION"     , _TL("Extension"),
		_TL("Extension of the input files, e.g. 'tif' or 'jp2'."),
		"tif"
	);

	Parameters.Add_Node("", "OUTPUT", _TL("Output"), _TL(""));

	Parameters.Add_FilePath("OUTPUT",
		"OUTPUT_DIR"    , _TL("Directory"),
		_TL(""),
		NULL, NULL, true, true
	);

	Parameters.Add_String("OUTPUT",
		"OUTPUT_EXT"    , _TL("Extension"),
		_TL("'sg-grd-z' or 'sg-grd' for SAGA grids, 'tif' for GeoTIFF."),
		"tif"
	);
}

//---------------------------------------------------------
CDL_Directory_Inference::~CDL_Directory_Inference(void)
{
	_Del_Tool();
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CSG_Parameters * CDL_Directory_Inference::_Get_Mirror(CSG_Parameters *pParameters)
{
	if( !pParameters )
	{
		return( NULL );
	}

	if( pParameters->Get_Identifier().Cmp("TOOL_PARAMETERS") == 0 )
	{
		return( pParameters );
	}

	return( (*pParameters)("TOOL_PARAMETERS") ? (*pParameters)("TOOL_PARAMETERS")->asParameters() : NULL );
}

//---------------------------------------------------------
bool CDL_Directory_Inference::On_Before_Execution(void)
{
	if( Parameters("TOOL")->asChoice()->Get_Count() < 2 )
	{
		_Fill_Tool_Choice();
	}

	return( CSG_Tool::On_Before_Execution() );
}

//---------------------------------------------------------
// the model tools of this library: name as item, ID as data
void CDL_Directory_Inference::_Fill_Tool_Choice(void)
{
	CSG_Parameter_Choice *pChoice = Parameters("TOOL")->asChoice();

	pChoice->Del_Items();
	pChoice->Add_Item(CSG_String::Format("<%s>", _TL("select a tool")), "");

	CSG_Tool_Library *pLibrary = SG_Get_Tool_Library_Manager().Get_Library(Get_Library(), true);

	for(int i=0; pLibrary && i<pLibrary->Get_Count(); i++)
	{
		CSG_Tool *pTool = pLibrary->Get_Tool(i);

		if( pTool && pTool->Get_ID().asInt() >= DI_FIRST_MODEL_ID )
		{
			pChoice->Add_Item(pTool->Get_Name(), pTool->Get_ID());
		}
	}

	pChoice->has_Changed();
	pChoice->Set_Value(0);
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
void CDL_Directory_Inference::_Del_Tool(void)
{
	if( m_pTool )
	{
		SG_Get_Tool_Library_Manager().Delete_Tool(m_pTool);

		m_pTool = NULL;
	}

	m_Inputs .Clear();
	m_Outputs.Clear();
}

//---------------------------------------------------------
// Creates an instance of the tool and mirrors its parameters into
// TOOL_PARAMETERS: everything except grid systems, input grids (they get
// a pattern and a band number) and output grids (they get a 'save' switch).
bool CDL_Directory_Inference::_Set_Tool(const CSG_String &ID, CSG_Parameters *pMirror)
{
	_Del_Tool();

	pMirror->Del_Parameters();

	if( ID.is_Empty() || !(m_pTool = SG_Get_Tool_Library_Manager().Create_Tool(Get_Library(), ID.asInt())) )
	{
		return( false );
	}

	CSG_Parameters *pTool = m_pTool->Get_Parameters();

	//-----------------------------------------------------
	for(int i=0; i<pTool->Get_Count(); i++)
	{
		CSG_Parameter *pParameter = pTool->Get_Parameter(i);

		switch( pParameter->Get_Type() )
		{
		case PARAMETER_TYPE_Grid:
			if( pParameter->is_Input () ) { m_Inputs .Add(pParameter->Get_Identifier()); }
			if( pParameter->is_Output() ) { m_Outputs.Add(pParameter->Get_Identifier()); }
			break;

		case PARAMETER_TYPE_Grid_List:
			if( pParameter->is_Output() ) { m_Outputs.Add(pParameter->Get_Identifier()); }
			break;

		default: break;
		}
	}
	
	//-----------------------------------------------------
	pMirror->Add_Node("", "DI_INPUT_FILES", _TL("Input Files"), _TL(""));

	for(int i=0; i<m_Inputs.Get_Count(); i++)
	{
		CSG_Parameter *pGrid = (*pTool)(m_Inputs[i]);

		pMirror->Add_String("DI_INPUT_FILES", m_Inputs[i] + "_PATTERN", pGrid->Get_Name(),
			_TL("File name pattern without extension, '*' stands for the scene, e.g. '*_B04'."),
			"*_" + m_Inputs[i]
		);

		pMirror->Add_Int   ("DI_INPUT_FILES", m_Inputs[i] + "_BAND"   , pGrid->Get_Name(),
			_TL("Band number in the multi band raster."),
			i + 1, 1, true
		);
	}

	// mandatory outputs are always saved, optional ones get a check box
	for(int i=0; i<m_Outputs.Get_Count(); i++)
	{
		CSG_Parameter *pOutput = (*pTool)(m_Outputs[i]);

		if( pOutput->is_Optional() )
		{
			if( !(*pMirror)("DI_OUTPUT_FILES") )
			{
				pMirror->Add_Node("", "DI_OUTPUT_FILES", _TL("Optional Outputs"), _TL("Optional outputs of the model to be saved as well."));
			}

			pMirror->Add_Bool("DI_OUTPUT_FILES", m_Outputs[i] + "_SAVE", pOutput->Get_Name(), _TL("Save this optional output."), false);
		}
	}
	
	//-----------------------------------------------------
	for(int i=0; i<pTool->Get_Count(); i++)
	{
		CSG_Parameter *pParameter = pTool->Get_Parameter(i);

		switch( pParameter->Get_Type() )
		{
		case PARAMETER_TYPE_Grid_System:
		case PARAMETER_TYPE_Grid:
		case PARAMETER_TYPE_Grid_List:
			break;

		default: {
			CSG_Parameter *pCopy = pMirror->Add_Parameter(pParameter);   // keeps identifier and parent

			if( pCopy )
			{
				pCopy->Set_Enabled(pParameter->is_Enabled());
			}
			break; }
		}
	}

	_Mirror_From_Tool(pMirror);

	return( true );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// value into the tool's own parameter, which runs the tool's callbacks
// (On_Parameter_Changed, On_Parameters_Enable)
void CDL_Directory_Inference::_Mirror_To_Tool(CSG_Parameter *pParameter)
{
	CSG_Parameter *pTarget = m_pTool ? m_pTool->Get_Parameters()->Get_Parameter(pParameter->Get_Identifier()) : NULL;

	if( pTarget && pTarget->Get_Type() == pParameter->Get_Type() )
	{
		pTarget->Assign(pParameter);
		pTarget->has_Changed();
	}
}

//---------------------------------------------------------
// values and enabled state back from the tool
void CDL_Directory_Inference::_Mirror_From_Tool(CSG_Parameters *pMirror)
{
	for(int i=0; m_pTool && i<pMirror->Get_Count(); i++)
	{
		CSG_Parameter *pCopy   = pMirror->Get_Parameter(i);
		CSG_Parameter *pSource = m_pTool->Get_Parameters()->Get_Parameter(pCopy->Get_Identifier());

		if( pSource && pSource->Get_Type() == pCopy->Get_Type() )
		{
			pCopy->Assign(pSource);
			pCopy->Set_Enabled(pSource->is_Enabled());
		}
	}

	_Enable_Files(pMirror);
}

//---------------------------------------------------------
// patterns or band numbers, only for the input grids the tool uses
void CDL_Directory_Inference::_Enable_Files(CSG_Parameters *pMirror)
{
	for(int i=0; i<m_Inputs.Get_Count(); i++)
	{
		CSG_Parameter *pGrid = m_pTool ? (*m_pTool->Get_Parameters())(m_Inputs[i]) : NULL;

		bool bUsed = pGrid && pGrid->is_Enabled();   // e.g. NIR only with the RGBI model

		pMirror->Set_Enabled(m_Inputs[i] + "_PATTERN", bUsed &&  m_bSingle);
		pMirror->Set_Enabled(m_Inputs[i] + "_BAND"   , bUsed && !m_bSingle);
	}
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
int CDL_Directory_Inference::On_Parameter_Changed(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
{
	CSG_Parameters *pMirror = _Get_Mirror(pParameters);
	
	if( pParameter->Cmp_Identifier("TOOL") && pMirror )
	{
		_Set_Tool(pParameter->asChoice()->Get_Data(), pMirror);
		// Refresh the parameter count in the GUI
		CSG_Parameter *pParameter_Parameters = pParameters->Get_Parameter("TOOL_PARAMETERS");
		if( pParameter_Parameters ) pParameter_Parameters->has_Changed();
	}

	else if( pMirror == pParameters && m_pTool )   // a mirrored parameter
	{
		_Mirror_To_Tool  (pParameter);
		_Mirror_From_Tool(pMirror);
	}

	return( CSG_Tool::On_Parameter_Changed(pParameters, pParameter) );
}

//---------------------------------------------------------
int CDL_Directory_Inference::On_Parameters_Enable(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
{
	if( pParameter->Cmp_Identifier("INPUT_TYPE") )
	{
		m_bSingle = pParameter->asInt() == 0;

		pParameters->Set_Enabled("PATTERN", !m_bSingle);

		CSG_Parameters *pMirror = _Get_Mirror(pParameters);

		if( pMirror )
		{
			_Enable_Files(pMirror);
		}
	}

	return( CSG_Tool::On_Parameters_Enable(pParameters, pParameter) );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// Name (without extension) against a pattern with at most one '*'. Key is
// the part the '*' stands for (empty without '*').
bool CDL_Directory_Inference::_Match(const CSG_String &Name, const CSG_String &Pattern, CSG_String &Key)
{
	int Star = Pattern.Find('*');

	if( Star < 0 )
	{
		Key.Clear(); return( Name.Cmp(Pattern) == 0 );
	}

	CSG_String Prefix = Pattern.Left(Star), Suffix = Pattern.Right(Pattern.Length() - Star - 1);

	if( Name.Length() < Prefix.Length() + Suffix.Length()
	||  Name.Left (Prefix.Length()).Cmp(Prefix) != 0
	||  Name.Right(Suffix.Length()).Cmp(Suffix) != 0 )
	{
		return( false );
	}

	Key = Name.Mid(Prefix.Length(), Name.Length() - Prefix.Length() - Suffix.Length());

	return( true );
}

//---------------------------------------------------------
// scene key -> (input grid identifier -> file)
bool CDL_Directory_Inference::_Find_Scenes(TDI_Scenes &Scenes)
{
	CSG_String Extension = Parameters("EXTENSION")->asString(); Extension.Trim(); Extension.Trim(true);

	if( Extension.Find('.') == 0 ) { Extension = Extension.Right(Extension.Length() - 1); }

	CSG_Strings Files;

	if( !SG_Dir_List_Files(Files, Parameters("DIRECTORY")->asString(), Extension, Parameters("RECURSIVE")->asBool()) || Files.Get_Count() < 1 )
	{
		Error_Fmt("%s: %s (*.%s)", _TL("no input files found"), Parameters("DIRECTORY")->asString(), Extension.c_str());

		return( false );
	}

	CSG_Parameters *pMirror = _Get_Mirror(&Parameters);

	bool bSingle = Parameters("INPUT_TYPE")->asInt() == 0;

	std::vector<CSG_String> Used;   // enabled input grids

	for(int i=0; i<m_Inputs.Get_Count(); i++)
	{
		CSG_Parameter *pGrid = (*m_pTool->Get_Parameters())(m_Inputs[i]);

		if( pGrid && pGrid->is_Enabled() )
		{
			Used.push_back(m_Inputs[i]);
		}
	}

	//-----------------------------------------------------
	for(int i=0; i<Files.Get_Count(); i++)
	{
		CSG_String Name = SG_File_Get_Name(Files[i], false), Key;

		if( bSingle )
		{
			for(size_t j=0; j<Used.size(); j++)
			{
				if( _Match(Name, (*pMirror)(Used[j] + "_PATTERN")->asString(), Key) )
				{
					Scenes[Key][Used[j]] = Files[i];
				}
			}
		}
		else if( _Match(Name, Parameters("PATTERN")->asString(), Key) )
		{
			for(size_t j=0; j<Used.size(); j++)
			{
				Scenes[Key][Used[j]] = Files[i];
			}
		}
	}

	//-----------------------------------------------------
	for(auto Scene=Scenes.begin(); Scene!=Scenes.end(); )   // complete scenes only
	{
		if( Scene->second.size() < Used.size() )
		{
			Message_Fmt("\n%s: %s (%d/%d %s)", _TL("incomplete scene skipped"), Scene->first.c_str(),
				(int)Scene->second.size(), (int)Used.size(), _TL("files")
			);

			Scene = Scenes.erase(Scene);
		}
		else
		{
			Scene++;
		}
	}

	if( Scenes.empty() )
	{
		Error_Set(_TL("no complete scene found, check the file name patterns"));

		return( false );
	}

	Message_Fmt("\n%s: %d", _TL("scenes"), (int)Scenes.size());

	return( true );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
bool CDL_Directory_Inference::On_Execute(void)
{
	if( !m_pTool )
	{
		Error_Set(_TL("no tool selected")); return( false );
	}

	CSG_Parameters *pMirror = _Get_Mirror(&Parameters);   // make sure the tool has the current values

	for(int i=0; i<pMirror->Get_Count(); i++)
	{
		_Mirror_To_Tool(pMirror->Get_Parameter(i));
	}

	TDI_Scenes Scenes;

	if( !_Find_Scenes(Scenes) )
	{
		return( false );
	}

	//-----------------------------------------------------
	int n = 0, nFailed = 0;

	for(auto Scene=Scenes.begin(); Scene!=Scenes.end() && Process_Get_Okay(); Scene++, n++)
	{
		Message_Fmt("\n\n[%d/%d] %s", n + 1, (int)Scenes.size(), Scene->first.c_str());

		if( !_Run_Scene(Scene->first, Scene->second) )
		{
			Message_Fmt("\n%s: %s", _TL("failed"), Scene->first.c_str()); nFailed++;
		}
	}

	Message_Fmt("\n\n%s: %d, %s: %d", _TL("scenes processed"), n - nFailed, _TL("failed"), nFailed);

	return( nFailed < n );
}

//---------------------------------------------------------
bool CDL_Directory_Inference::_Run_Scene(const CSG_String &Key, const TDI_Files &Files)
{
	CSG_Data_Manager Data;   // inputs and the tool's outputs of this scene, freed at the end

	CSG_Parameters *pMirror = _Get_Mirror(&Parameters), *pTool = m_pTool->Get_Parameters();

	bool bSingle = Parameters("INPUT_TYPE")->asInt() == 0;

	//-----------------------------------------------------
	for(auto File=Files.begin(); File!=Files.end(); File++)
	{
		int Band = bSingle ? 1 : (*pMirror)(File->first + "_BAND")->asInt();

		CSG_Grid *pGrid = _Get_Grid(Data, File->second, Band);

		if( !pGrid )
		{
			Message_Fmt("\n%s: %s (%s %d)", _TL("could not load"), File->second.c_str(), _TL("band"), Band);

			return( false );
		}

		CSG_Parameter *pInput = (*pTool)(File->first);

		if( pInput->Get_Parent() && pInput->Get_Parent()->Get_Type() == PARAMETER_TYPE_Grid_System )
		{
			pInput->Get_Parent()->Set_Value((void *)&pGrid->Get_System());
		}

		pInput->Set_Value(pGrid);
	}

	for(int i=0; i<m_Outputs.Get_Count(); i++)
	{
		CSG_Parameter *pOutput = (*pTool)(m_Outputs[i]);

		if( pOutput->Get_Type() == PARAMETER_TYPE_Grid )
		{
			pOutput->Set_Value(_Save_Output(pMirror, m_Outputs[i]) ? DATAOBJECT_CREATE : DATAOBJECT_NOTSET);
		}
	}

	//-----------------------------------------------------
	m_pTool->Set_Manager(&Data);

	bool bResult = m_pTool->Execute();

	m_pTool->Set_Manager(NULL);

	//-----------------------------------------------------
	for(int i=0; bResult && i<m_Outputs.Get_Count(); i++)
	{
		if( !_Save_Output(pMirror, m_Outputs[i]) )
		{
			continue;
		}

		CSG_Parameter *pOutput = (*pTool)(m_Outputs[i]);

		if( pOutput->Get_Type() == PARAMETER_TYPE_Grid && pOutput->asGrid() )
		{
			bResult = _Save(pOutput->asGrid(), Key) && bResult;
		}
		else if( pOutput->Get_Type() == PARAMETER_TYPE_Grid_List )
		{
			for(int j=0; j<pOutput->asGridList()->Get_Grid_Count(); j++)
			{
				bResult = _Save(pOutput->asGridList()->Get_Grid(j), Key) && bResult;
			}
		}
	}

	//-----------------------------------------------------
	for(int i=0; i<m_Inputs.Get_Count(); i++)   // no dangling pointers into Data
	{
		(*pTool)(m_Inputs[i])->Set_Value(DATAOBJECT_NOTSET);
	}

	for(int i=0; i<m_Outputs.Get_Count(); i++)
	{
		CSG_Parameter *pOutput = (*pTool)(m_Outputs[i]);

		if( pOutput->Get_Type() == PARAMETER_TYPE_Grid_List )
		{
			for(int j=0; j<pOutput->asGridList()->Get_Grid_Count(); j++)
			{
				delete(pOutput->asGridList()->Get_Grid(j));   // created by the tool, not in Data
			}

			pOutput->asGridList()->Del_Items();
		}
		else
		{
			pOutput->Set_Value(DATAOBJECT_NOTSET);
		}
	}

	return( bResult );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// Band of a raster file (1-based). SAGA formats directly, others through
// the data manager's import (GDAL); multi band files may come as a grid
// collection or as single grids.
CSG_Grid * CDL_Directory_Inference::_Get_Grid(CSG_Data_Manager &Data, const CSG_String &File, int Band)
{
	size_t nBefore = Data.Grid().Count();

	CSG_Data_Object *pObject = Data.Add(File);

	if( !pObject )
	{
		return( NULL );
	}

	if( pObject->Get_ObjectType() == SG_DATAOBJECT_TYPE_Grids )
	{
		CSG_Grids *pGrids = (CSG_Grids *)pObject;

		return( Band >= 1 && Band <= pGrids->Get_NZ() ? pGrids->Get_Grid_Ptr(Band - 1) : NULL );
	}

	if( pObject->Get_ObjectType() == SG_DATAOBJECT_TYPE_Grid )
	{
		size_t i = nBefore + (size_t)(Band - 1);   // one grid per band, in file order

		return( i < Data.Grid().Count() ? (CSG_Grid *)Data.Grid().Get(i) : (Band == 1 ? (CSG_Grid *)pObject : NULL) );
	}

	return( NULL );
}

//---------------------------------------------------------
// mandatory outputs always (no check box), optional ones if switched on
bool CDL_Directory_Inference::_Save_Output(CSG_Parameters *pMirror, const CSG_String &ID)
{
	CSG_Parameter *pSave = pMirror ? (*pMirror)(ID + "_SAVE") : NULL;

	return( pSave ? pSave->asBool() : true );
}

//---------------------------------------------------------
bool CDL_Directory_Inference::_Save(CSG_Grid *pGrid, const CSG_String &Key)
{
	CSG_String Extension = Parameters("OUTPUT_EXT")->asString(); Extension.Trim(); Extension.Trim(true);

	if( Extension.Find('.') == 0 ) { Extension = Extension.Right(Extension.Length() - 1); }

	CSG_String Name = pGrid->Get_Name(); Name.Replace(" ", "_"); Name.Replace("/", "_"); Name.Replace("\\", "_");

	if( !Key.is_Empty() )
	{
		Name = Key + "_" + Name;
	}

	CSG_String File = SG_File_Make_Path(Parameters("OUTPUT_DIR")->asString(), Name, Extension);

	bool bResult = false;

	if( !Extension.CmpNoCase("sg-grd-z") || !Extension.CmpNoCase("sg-grd") )
	{
		bResult = pGrid->Save(File);
	}
	else if( !Extension.CmpNoCase("tif") || !Extension.CmpNoCase("tiff") )
	{
		// io_gdal, "Export GeoTIFF"
		SG_RUN_TOOL(bResult, "io_gdal", 2,
			    SG_TOOL_PARAMLIST_ADD("GRIDS", pGrid)
			&&  SG_TOOL_PARAMETER_SET("FILE" , File )
		);
	}
	else
	{
		Message_Fmt("\n%s: %s", _TL("unsupported output extension"), Extension.c_str());

		return( false );
	}

	Message_Fmt("\n%s: %s", bResult ? _TL("saved") : _TL("failed to save"), File.c_str());

	return( bResult );
}
