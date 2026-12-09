// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_model_run.cpp                                    //
//                                                      //
//////////////////////////////////////////////////////////

#include "dl_model_run.h"
#include "dl_process.h"

#include <cmath>
#include <vector>


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
// SAGA strings <-> UTF-8 (the protocol is UTF-8 throughout)
static std::string to_utf8(const CSG_String &s)
{
	return( s.to_StdString() );
}

static CSG_String from_utf8(const std::string &s)
{
	return( CSG_String::from_UTF8(s.c_str(), s.size()) );   // static
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_Model_Run::CDL_Model_Run(void)
{
	Set_Name		(_TL("Run Python Model"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Runs a Python model script on the selected bands. Grid data are passed to the "
		"script through stdin, results come back through stdout (saga-deep-learning protocol), "
		"no temporary files are written. The script is started with 'uv run --script', "
		"so its dependencies are installed automatically from the script header on the "
		"first run, or alternatively with a Python interpreter of your choice."
	));

	//-----------------------------------------------------
	Parameters.Add_Grid_List("",
		"BANDS"     , _TL("Bands"),
		_TL("Input bands in the order the model expects them."),
		PARAMETER_INPUT
	);

	Parameters.Add_Grid_List("",
		"RESULT"    , _TL("Result"),
		_TL(""),
		PARAMETER_OUTPUT
	);

	Parameters.Add_FilePath("",
		"SCRIPT"    , _TL("Model Script"),
		_TL("The model's run.py."),
		CSG_String::Format("%s (*.py)|*.py|%s|*.*", _TL("Python Scripts"), _TL("All Files"))
	);

	Parameters.Add_Choice("",
		"RUNNER"    , _TL("Run with"),
		_TL(""),
		CSG_String::Format("%s|%s",
			_TL("uv"),
			_TL("Python interpreter")
		), 0
	);

	Parameters.Add_FilePath("RUNNER",
		"EXECUTABLE", _TL("Executable"),
		_TL("Full path of uv or python. Leave empty to search 'uv' or 'python' in PATH."),
		CSG_String::Format("%s|*.*", _TL("All Files"))
	);

	Parameters.Add_String("",
		"PARAMS"    , _TL("Model Parameters"),
		_TL("JSON object handed to the model script, e.g. {\"inference_device\": \"cuda\"}"),
		"{}"
	);
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
bool CDL_Model_Run::On_Execute(void)
{
	CSG_Parameter_Grid_List *pBands = Parameters("BANDS")->asGridList();

	int nBands = pBands->Get_Grid_Count(), NX = Get_NX(), NY = Get_NY();

	if( nBands < 1 )
	{
		Error_Set(_TL("no input bands")); return( false );
	}

	//-----------------------------------------------------
	// command line
	std::string Script = to_utf8(Parameters("SCRIPT")->asString());
	std::string Exe    = to_utf8(Parameters("EXECUTABLE")->asString());

	if( !SG_File_Exists(Parameters("SCRIPT")->asString()) )
	{
		Error_Set(_TL("model script not found")); return( false );
	}

	std::vector<std::string> Cmd;

	if( Parameters("RUNNER")->asInt() == 0 )   // uv
	{
		Cmd = { Exe.empty() ? "uv" : Exe, "run", "--script", Script };   // no --quiet: download lines are shown
	}
	else                                       // python
	{
		Cmd = { Exe.empty() ? "python" : Exe, Script };
	}

	//-----------------------------------------------------
	// request: header + float32 (band, row, col), row 0 = north, NaN = NoData
	std::string Params = to_utf8(Parameters("PARAMS")->asString());

	if( Params.find_first_not_of(" \t\r\n") == std::string::npos ) { Params = "{}"; }

	std::string Request = "{\"version\": 1, \"shape\": ["
		+ std::to_string(nBands) + ", " + std::to_string(NY) + ", " + std::to_string(NX)
		+ "], \"dtype\": \"float32\", \"params\": " + Params + "}";

	Process_Set_Text(_TL("preparing data"));

	std::vector<float> Data((size_t)nBands * NY * NX);

	for(int b=0; b<nBands; b++)
	{
		CSG_Grid *pGrid = pBands->Get_Grid(b);

		#pragma omp parallel for
		for(int y=0; y<NY; y++)
		{
			int yy = NY - 1 - y;   // SAGA row 0 is the southernmost

			float *pRow = Data.data() + ((size_t)b * NY + y) * NX;

			for(int x=0; x<NX; x++)
			{
				pRow[x] = pGrid->is_NoData(x, yy) ? NAN : pGrid->asFloat(x, yy);
			}
		}
	}

	//-----------------------------------------------------
	Process_Set_Text(_TL("running model"));

	SDL_Result_Header Header; std::vector<char> Result; std::string Error;

	SDL_Callbacks Callbacks;

	Callbacks.Log      = [this](const std::string &Text) { Message_Add(from_utf8(Text)); };
	Callbacks.Progress = [this](double Percent         ) { return( Set_Progress(Percent, 100.) ); };
	Callbacks.Idle     = [this](void                   ) { return( Process_Get_Okay(false) ); };
	Callbacks.Setup    = [this](const std::string &Line, double Percent)
	{
		Message_Add(from_utf8(Line)); if( Percent >= 0. ) { Set_Progress(Percent, 100.); }
	};

	bool bOkay = DL_Run_Model(Cmd, Request, Data.data(), Data.size(), Header, Result, Callbacks, Error);

	std::vector<float>().swap(Data);   // free the input copy before building the output

	if( !bOkay )
	{
		Error_Set(from_utf8(Error)); return( false );
	}

	if( Header.nRows != NY || Header.nCols != NX )
	{
		Error_Fmt("%s: %d x %d, %s %d x %d", _TL("model returned a different grid size"),
			Header.nCols, Header.nRows, _TL("expected"), NX, NY
		);

		return( false );
	}

	//-----------------------------------------------------
	TSG_Data_Type Type =
		Header.Type == "uint8"   ? SG_DATATYPE_Byte  :
		Header.Type == "int16"   ? SG_DATATYPE_Short :
		Header.Type == "uint16"  ? SG_DATATYPE_Word  :
		Header.Type == "int32"   ? SG_DATATYPE_Int   :
		Header.Type == "float32" ? SG_DATATYPE_Float : SG_DATATYPE_Double;

	bool bNoData_Value = Header.bNoData && !std::isnan(Header.NoData);

	CSG_Parameter_Grid_List *pResult = Parameters("RESULT")->asGridList();

	pResult->Del_Items();

	for(int b=0; b<Header.nBands; b++)
	{
		CSG_Grid *pGrid = SG_Create_Grid(Get_System(), Type);

		pGrid->Set_Name(b < (int)Header.Names.size()
			? from_utf8(Header.Names[b]) : CSG_String::Format("%s %d", _TL("Band"), b + 1)
		);

		if( bNoData_Value )
		{
			pGrid->Set_NoData_Value(Header.NoData);
		}

		#pragma omp parallel for
		for(int y=0; y<NY; y++)
		{
			int yy = NY - 1 - y;

			size_t i = ((size_t)b * NY + y) * NX;

			for(int x=0; x<NX; x++, i++)
			{
				double v = Header.Get_Value(Result.data(), i);

				if( std::isnan(v) || (bNoData_Value && v == Header.NoData) )
				{
					pGrid->Set_NoData(x, yy);
				}
				else
				{
					pGrid->Set_Value(x, yy, v);
				}
			}
		}

		pResult->Add_Item(pGrid);
	}

	return( true );
}
