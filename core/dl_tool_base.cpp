// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_tool_base.cpp                                    //
//                                                      //
//////////////////////////////////////////////////////////

#include "dl_tool_base.h"

#include <cmath>
#include <cstring>

#include <cstdlib>
#include "dl_protocol_py.h"

#include <cmath>
#include <cstdio>
#include <charconv>
#include <limits>


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
std::string CDL_Tool_Base::to_utf8(const CSG_String &s)
{
	return( s.to_StdString() );
}

//---------------------------------------------------------
CSG_String CDL_Tool_Base::from_utf8(const std::string &s)
{
	return( CSG_String::from_UTF8(s.c_str(), s.size()) );   // static
}

//---------------------------------------------------------
std::string CDL_Tool_Base::to_JSON(double d)
{
	if( !std::isfinite(d) ) { return( "null" ); }

	char s[32]; snprintf(s, sizeof(s), "%.17g", d);

	for(char *p=s; *p; p++) { if( *p == ',' ) { *p = '.'; } }   // in case of a locale with decimal comma

	return( s );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
template <typename T>
static void DL_Get_Row_Raw(const CSG_Grid *pGrid, int Row, char *Buffer)
{
	int yy = pGrid->Get_NY() - 1 - Row;   // SAGA row 0 is the southernmost

	for(int x=0; x<pGrid->Get_NX(); x++)
	{
		T v = (T)pGrid->asDouble(x, yy, false);   // raw, NoData cells keep their raw value

		memcpy(Buffer + x * sizeof(T), &v, sizeof(T));
	}
}

//---------------------------------------------------------
static void DL_Get_Row_Float(const CSG_Grid *pGrid, int Row, char *Buffer)
{
	int yy = pGrid->Get_NY() - 1 - Row;

	for(int x=0; x<pGrid->Get_NX(); x++)
	{
		float v = pGrid->is_NoData(x, yy) ? NAN : pGrid->asFloat(x, yy);   // scaled

		memcpy(Buffer + x * sizeof(float), &v, sizeof(float));
	}
}

//---------------------------------------------------------
SDL_Input_Band DL_Input_Band(const CSG_Grid *pGrid, bool bNative, std::string *JSON)
{
	SDL_Input_Band Band;

	double Min = 0., Max = 0.; bool bInteger = true;

	#define DL_RAW(T, Name) Band.Type = Name; Band.Type_Size = sizeof(T);\
		Min = (double)(std::numeric_limits<T>::lowest)(); Max = (double)(std::numeric_limits<T>::max)();\
		Band.Get_Row = [pGrid](int Row, char *Buffer) { DL_Get_Row_Raw<T>(pGrid, Row, Buffer); }

	switch( bNative ? pGrid->Get_Type() : SG_DATATYPE_Undefined )
	{
	case SG_DATATYPE_Bit   :
	case SG_DATATYPE_Byte  : DL_RAW(uint8_t , "uint8"  ); break;
	case SG_DATATYPE_Char  : DL_RAW(int8_t  , "int8"   ); break;
	case SG_DATATYPE_Word  : DL_RAW(uint16_t, "uint16" ); break;
	case SG_DATATYPE_Short : DL_RAW(int16_t , "int16"  ); break;
	case SG_DATATYPE_DWord : DL_RAW(uint32_t, "uint32" ); break;
	case SG_DATATYPE_Int   : DL_RAW(int32_t , "int32"  ); break;
	case SG_DATATYPE_ULong : DL_RAW(uint64_t, "uint64" ); break;
	case SG_DATATYPE_Long  : DL_RAW(int64_t , "int64"  ); break;
	case SG_DATATYPE_Float : DL_RAW(float   , "float32"); bInteger = false; break;
	case SG_DATATYPE_Double: DL_RAW(double  , "float64"); bInteger = false; break;

	default:   // converted: float32, scaled, NaN = NoData
		Band.Type = "float32"; Band.Type_Size = sizeof(float);
		Band.Get_Row = [pGrid](int Row, char *Buffer) { DL_Get_Row_Float(pGrid, Row, Buffer); };

		if( JSON ) { *JSON = "{\"dtype\": \"float32\", \"nodata\": null, \"scale\": 1, \"offset\": 0}"; }

		return( Band );
	}

	#undef DL_RAW

	//-----------------------------------------------------
	if( JSON )
	{
		// raw NoData values as SAGA's is_NoData_Value() sees them: a range if
		// lower < upper, else the lower value alone (NaN is always NoData)
		double Lo = pGrid->Get_NoData_Value(false), Hi = pGrid->Get_NoData_Value(true);

		if( !(Lo < Hi) ) { Hi = Lo; }

		std::string NoData = "null";

		if( bInteger )   // only values the type can hold
		{
			Lo = (std::max)(Min, std::ceil (Lo));
			Hi = (std::min)(Max, std::floor(Hi));
		}

		if( std::isfinite(Lo) && std::isfinite(Hi) && Lo <= Hi )
		{
			NoData = "[" + CDL_Tool_Base::to_JSON(Lo) + ", " + CDL_Tool_Base::to_JSON(Hi) + "]";
		}

		*JSON = "{\"dtype\": \"" + Band.Type + "\", \"nodata\": " + NoData
			+ ", \"scale\": "  + CDL_Tool_Base::to_JSON(pGrid->is_Scaled() ? pGrid->Get_Scaling() : 1.)
			+ ", \"offset\": " + CDL_Tool_Base::to_JSON(pGrid->is_Scaled() ? pGrid->Get_Offset () : 0.) + "}";
	}

	return( Band );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
void CDL_Tool_Base::Add_Python_Parameters(bool bDevice)
{
	Parameters.Add_Node("", "PYTHON", _TL("Python"), _TL(""));

	if( bDevice )
	{
		CSG_Parameter_Choice *pDevice =  Parameters.Add_Choice("PYTHON",
			"DEVICE"    , _TL("Device"),
			_TL("'automatic' prefers CUDA, then Apple MPS, then CPU."), 
			"", 0
		)->asChoice();
			
		pDevice->Add_Item(_TL("automatic"	 ), ""    );	// -> null
		pDevice->Add_Item(_TL("CPU"			 ), "cpu" );
		pDevice->Add_Item(_TL("CUDA (NVIDIA)"), "cuda");
		pDevice->Add_Item(_TL("MPS (Apple)"	 ), "mps" );
		pDevice->Set_Value(0);
				
				
	}

	Parameters.Add_Choice("PYTHON",
		"RUNNER"    , _TL("Run with"),
		_TL("With 'uv' a Python environment with all dependencies is created automatically on the first run (needs internet, can take a few minutes). "
		    "With 'Python interpreter' the required packages must already be installed there."),
		CSG_String::Format("%s|%s",
			_TL("uv"),
			_TL("Python interpreter")
		), 0
	);

	Parameters.Add_FilePath("PYTHON",
		"EXECUTABLE", _TL("Executable"),
		_TL("Full path of uv or python. Leave empty to search 'uv' or 'python' in PATH."),
		CSG_String::Format("%s|*.*", _TL("All Files"))
	);
}

//---------------------------------------------------------
CSG_String CDL_Tool_Base::Get_Device(void)
{
	return( Parameters("DEVICE") ? Parameters("DEVICE")->asChoice()->Get_Data() : CSG_String("") );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
bool CDL_Tool_Base::Run_Model(const char *Script, const std::vector<std::string> &_Packages,
	const std::vector<CSG_Grid *> &Bands, const std::string &Params_JSON, int nBands_Expected, bool bScaled, bool bTorch)
{
	std::vector<std::string> Packages(_Packages);

	if( bTorch && *DL_TORCH_REQUIREMENT )
	{
		Packages.push_back(DL_TORCH_REQUIREMENT);
	}

	Free_Result();

	const int NX = Get_NX(), NY = Get_NY(), nBands = (int)Bands.size();

	if( nBands < 1 )
	{
		Error_Set(_TL("no input bands")); return( false );
	}

	//-----------------------------------------------------
	std::vector<std::string> Cmd = DL_Python_Command(
		Parameters("RUNNER")->asInt() == 0,
		to_utf8(Parameters("EXECUTABLE")->asString()),
		DL_PYTHON_VERSION, Packages,
		std::string(DL_Protocol_Script) + Script
	);

	//-----------------------------------------------------
	// protocol 2: each band in its own data type, one 'D' frame per band,
	// rows streamed from the grids (no copy of the whole input)
	SDL_Input Input; Input.nRows = NY; Input.nCols = NX; Input.bOne_Frame = false;

	std::string Bands_JSON;

	for(int b=0; b<nBands; b++)
	{
		if( !Bands[b] || Bands[b]->Get_NX() != NX || Bands[b]->Get_NY() != NY )
		{
			Error_Set(_TL("input band does not match the grid system")); return( false );
		}

		std::string JSON; Input.Bands.push_back(DL_Input_Band(Bands[b], true, &JSON));

		Bands_JSON += (b > 0 ? ", " : "") + JSON;
	}

	std::string Request = "{\"version\": 2, \"shape\": ["
		+ std::to_string(nBands) + ", " + std::to_string(NY) + ", " + std::to_string(NX)
		+ "], \"bands\": [" + Bands_JSON + "], \"cellsize\": " + to_JSON(Get_Cellsize())
		// upper left corner of the upper left cell, SAGA's extent refers to cell centres
		+ ", \"georef\": {\"x_min\": " + to_JSON(Get_XMin() - 0.5 * Get_Cellsize())
		+ ", \"y_max\": " + to_JSON(Get_YMax() + 0.5 * Get_Cellsize())
		+ ", \"cellsize\": " + to_JSON(Get_Cellsize()) + "}"
		+ ", \"params\": " + (Params_JSON.empty() ? std::string("{}") : Params_JSON) + "}";

	//-----------------------------------------------------
	CSG_String Running = CSG_String::Format("%s: %s", _TL("running"), Get_Name().c_str());

	Process_Set_Text(Running);

	bool bSetup = false;   // true while uv prepares the environment

	SDL_Callbacks Callbacks;

	Callbacks.Setup    = [this, &bSetup](const std::string &Line, double Percent)
	{
		if( !bSetup )
		{
			bSetup = true;

			Process_Set_Text(_TL("preparing Python environment (first run downloads packages)"));
		}

		Message_Add(from_utf8(Line));

		if( Percent >= 0. )
		{
			Set_Progress(Percent, 100.);
		}
	};

	Callbacks.Log      = [this, &bSetup, &Running](const std::string &Text)
	{
		if( bSetup ) { bSetup = false; Process_Set_Text(Running); }

		Message_Add(from_utf8(Text));
	};

	Callbacks.Progress = [this, &bSetup, &Running](double Percent)
	{
		if( bSetup ) { bSetup = false; Process_Set_Text(Running); }

		return( Set_Progress(Percent, 100.) );
	};

	Callbacks.Shapes   = [this](std::vector<char> &Bytes)
	{
		m_Shapes.push_back(std::vector<char>()); m_Shapes.back().swap(Bytes);
	};

	Callbacks.Idle     = [this](void)
	{
		return( Process_Get_Okay(false) );
	};

	std::string Error;

	bool bOkay = DL_Run_Model(Cmd, Request, Input, m_Header, m_Result, Callbacks, Error);

	if( !bOkay )
	{
		Free_Result(); Error_Set(from_utf8(Error)); return( false );
	}

	// same grid, or (bScaled) rows and columns times the same integer
	m_Scale = m_Header.nRows / NY;

	bool bShape = m_Header.nRows == NY * m_Scale && m_Header.nCols == NX * m_Scale && m_Scale >= 1 && (bScaled || m_Scale == 1);

	if( !bShape || (nBands_Expected >= 0 && m_Header.nBands != nBands_Expected) )
	{
		Error_Fmt("%s: %d x %d x %d", _TL("unexpected result shape"), m_Header.nBands, m_Header.nRows, m_Header.nCols);

		Free_Result(); return( false );
	}

	return( true );
}

//---------------------------------------------------------
// same extent, cell size divided by the scale factor
CSG_Grid_System CDL_Tool_Base::Get_Result_System(void)
{
	if( m_Scale <= 1 )
	{
		return( Get_System() );
	}

	double Cellsize = Get_Cellsize() / m_Scale;

	return( CSG_Grid_System(Cellsize,
		Get_XMin() - 0.5 * Get_Cellsize() + 0.5 * Cellsize,   // SAGA's extent refers to cell centres
		Get_YMin() - 0.5 * Get_Cellsize() + 0.5 * Cellsize,
		Get_NX() * m_Scale, Get_NY() * m_Scale
	));
}

//---------------------------------------------------------
bool CDL_Tool_Base::Get_Result(int Band, CSG_Grid *pGrid)
{
	if( !pGrid || Band < 0 || Band >= m_Header.nBands || m_Result.empty() )
	{
		return( false );
	}

	const int NX = m_Header.nCols, NY = m_Header.nRows;

	if( pGrid->Get_NX() != NX || pGrid->Get_NY() != NY )
	{
		return( false );
	}

	bool bNoData = m_Header.bNoData && !std::isnan(m_Header.NoData);

	#pragma omp parallel for
	for(int y=0; y<NY; y++)
	{
		int yy = NY - 1 - y;

		size_t i = ((size_t)Band * NY + y) * NX;

		for(int x=0; x<NX; x++, i++)
		{
			double v = m_Header.Get_Value(m_Result.data(), i);

			if( std::isnan(v) || (bNoData && v == m_Header.NoData) )
			{
				pGrid->Set_NoData(x, yy);
			}
			else
			{
				pGrid->Set_Value(x, yy, v);   // equals pGrid's NoData value -> NoData anyway
			}
		}
	}

	return( true );
}

//---------------------------------------------------------
CSG_String CDL_Tool_Base::Get_Result_Name(int Band, const CSG_String &Default)
{
	return( Band >= 0 && Band < (int)m_Header.Names.size() ? from_utf8(m_Header.Names[Band]) : Default );
}

//---------------------------------------------------------
void CDL_Tool_Base::Free_Result(void)
{
	m_Header = SDL_Result_Header();

	std::vector<char>().swap(m_Result);

	m_Shapes.clear();

	m_Scale = 1;
}

//---------------------------------------------------------
// Payload of a 'V' frame (send_shapes() in dl_protocol.py), little endian:
// uint32 header size, header JSON { "name", "type", "fields": [{ "name",
// "type" }] }, then per record: uint32 WKB size, WKB, one value per field
// (int: int64, double: float64, string: uint32 size + UTF-8).
bool CDL_Tool_Base::Get_Result_Shapes(int Index, CSG_Shapes *pShapes)
{
	if( !pShapes || Index < 0 || Index >= Get_Result_Shapes_Count() )
	{
		return( false );
	}

	const std::vector<char> &B = m_Shapes[Index]; size_t Pos = 0;

	auto Read = [&B, &Pos](void *p, size_t n) -> bool
	{
		if( Pos + n > B.size() ) { return( false ); }

		if( n > 0 ) { memcpy(p, B.data() + Pos, n); } Pos += n; return( true );
	};

	uint32_t n = 0;

	if( !Read(&n, 4) || Pos + n > B.size() )
	{
		return( false );
	}

	CSG_MetaData Header;

	if( !Header.from_JSON(from_utf8(std::string(B.data() + Pos, n))) )
	{
		return( false );
	}

	Pos += n;

	//-----------------------------------------------------
	CSG_String Type = _Get_Content(&Header, "type");

	pShapes->Create(
		Type.Cmp("point") == 0 ? SHAPE_TYPE_Point :
		Type.Cmp("line" ) == 0 ? SHAPE_TYPE_Line  : SHAPE_TYPE_Polygon,
		_Get_Content(&Header, "name")
	);

	std::vector<const CSG_MetaData *> Fields; _Get_Items(&Header, "fields", Fields);

	std::vector<char> Kinds;   // 'i', 'd', 's'

	for(size_t i=0; i<Fields.size(); i++)
	{
		CSG_String Kind = _Get_Content(Fields[i], "type");

		Kinds.push_back(Kind.Cmp("int") == 0 ? 'i' : Kind.Cmp("double") == 0 ? 'd' : 's');

		pShapes->Add_Field(_Get_Content(Fields[i], "name"),
			Kinds.back() == 'i' ? SG_DATATYPE_Long : Kinds.back() == 'd' ? SG_DATATYPE_Double : SG_DATATYPE_String
		);
	}

	//-----------------------------------------------------
	while( Pos < B.size() )
	{
		if( !Read(&n, 4) || Pos + n > B.size() )
		{
			return( false );
		}

		CSG_Bytes WKB((const BYTE *)B.data() + Pos, (int)n); Pos += n;

		CSG_Shape *pShape = pShapes->Add_Shape();

		if( !CSG_Shapes_OGIS_Converter::from_WKBinary(WKB, pShape) )
		{
			pShapes->Del_Shape(pShape); return( false );
		}

		for(size_t i=0; i<Kinds.size(); i++)
		{
			if( Kinds[i] == 'i' )
			{
				int64_t v; if( !Read(&v, 8) ) { return( false ); } pShape->Set_Value((int)i, (double)v);
			}
			else if( Kinds[i] == 'd' )
			{
				double  v; if( !Read(&v, 8) ) { return( false ); }

				if( std::isnan(v) ) { pShape->Set_NoData((int)i); } else { pShape->Set_Value((int)i, v); }
			}
			else
			{
				uint32_t m; if( !Read(&m, 4) || Pos + m > B.size() ) { return( false ); }

				pShape->Set_Value((int)i, from_utf8(std::string(B.data() + Pos, m))); Pos += m;
			}
		}
	}

	return( true );
}

//---------------------------------------------------------
CSG_MetaData * CDL_Tool_Base::Add_JSON(CSG_MetaData &P, const CSG_String &Key, const CSG_String &Value)
{
	// null needs content as well, to_JSON() skips leaves without content
	// (from_JSON() also stores null as content "null" with type "null")
	CSG_MetaData *pChild = P.Add_Child(Key, Value.is_Empty() ? CSG_String("null") : Value);
	pChild->Set_Property("type", Value.is_Empty() ? "null" : "string");
	return( pChild );
}

//---------------------------------------------------------
CSG_MetaData * CDL_Tool_Base::Add_JSON(CSG_MetaData &P, const CSG_String &Key, const char *Value)
{
	return( Add_JSON(P, Key, CSG_String(Value ? Value : "")) );  // nullptr -> null
}

//---------------------------------------------------------
CSG_MetaData * CDL_Tool_Base::Add_JSON(CSG_MetaData &P, const CSG_String &Key, bool Value)
{
	CSG_MetaData *pChild = P.Add_Child(Key, Value ? CSG_String("true") : CSG_String("false"));
	pChild->Set_Property("type", "boolean");
	return( pChild );
}

//---------------------------------------------------------
CSG_MetaData * CDL_Tool_Base::Add_JSON(CSG_MetaData &P, const CSG_String &Key, int Value)
{
	CSG_MetaData *pChild = P.Add_Child(Key, CSG_String::Format("%d", Value));
	pChild->Set_Property("type", "number");
	return( pChild );
}

//---------------------------------------------------------
CSG_MetaData * CDL_Tool_Base::Add_JSON(CSG_MetaData &P, const CSG_String &Key, double Value)
{
	CSG_String s = "null";
    if( std::isfinite(Value) )
	{
		char buf[32];
		auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), Value);
		if( ec == std::errc{} )
		{
			s = std::string(buf, ptr).c_str();
		}
	}

	CSG_MetaData *pChild = P.Add_Child(Key, s);
	pChild->Set_Property("type", "number");
	return( pChild );
}

//---------------------------------------------------------
CSG_MetaData * CDL_Tool_Base::Add_JSON_Array(CSG_MetaData &P, const CSG_String &Key)
{
	CSG_MetaData *pChild = P.Add_Child(Key);
	pChild->Set_Property("type", "array");
	return( pChild );
}

//---------------------------------------------------------
bool CDL_Tool_Base::Run_Model(const char *Script, const std::vector<std::string> &Packages,
	const std::vector<CSG_Grid *> &Bands, const CSG_MetaData &Params, int nBands_Expected, bool bScaled, bool bTorch)
{
	CSG_String JSON;

	if( !Params.to_JSON(JSON) )
	{
		Error_Set(_TL("failed to create the parameters JSON")); return( false );
	}

	// explicitly UTF-8, the script reads the request as UTF-8 (e.g. file paths with umlauts)
	return( Run_Model(Script, Packages, Bands, to_utf8(JSON), nBands_Expected, bScaled, bTorch) );
}

///////////////////////////////////////////////////////////
//                                                       //
//  Model description (models/<name>/<name>.json)        //
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
bool CDL_Tool_Base::Set_Model_Info(const char *JSON)
{
	m_Model_Info.Destroy();

	if( !JSON || !m_Model_Info.from_JSON(from_utf8(JSON)) )
	{
		SG_UI_Msg_Add_Error(CSG_String::Format("%s: %s", Get_Name().c_str(), _TL("failed to parse the model description (JSON)")));

		return( false );
	}

	_Add_Model_References();
	_Add_Model_Classes   ();

	return( true );
}

//---------------------------------------------------------
// kind "paper"  : authors, year, title, where, and doi or url (+ text)
// kind "website": url, text
// Link text of a DOI is "doi:<doi>".
void CDL_Tool_Base::_Add_Model_References(void)
{
	std::vector<const CSG_MetaData *> Items; _Get_Items(&m_Model_Info, "references", Items);

	for(size_t i=0; i<Items.size(); i++)
	{
		const CSG_MetaData *pRef = Items[i];

		CSG_String Kind = _Get_Content(pRef, "kind");
		CSG_String Link = _Get_Content(pRef, "url" );
		CSG_String Text = _Get_Content(pRef, "text");

		if( Kind.Cmp("paper") == 0 )
		{
			CSG_String DOI = _Get_Content(pRef, "doi");

			if( !DOI.is_Empty() )
			{
				Link = "https://doi.org/" + DOI;
				Text = "doi:" + DOI;
			}

			Add_Reference(
				_Get_Content(pRef, "authors"), _Get_Content(pRef, "year"),
				_Get_Content(pRef, "title"  ), _Get_Content(pRef, "where"),
				Link.is_Empty() ? NULL : Link.c_str(), Text.is_Empty() ? NULL : Text.c_str()
			);
		}
		else if( !Link.is_Empty() )   // "website" and anything unknown with a link
		{
			Add_Reference(Link, Text.is_Empty() ? NULL : Text.c_str());
		}
	}
}

//---------------------------------------------------------
// classes: { "nodata": n, "items": [ { "value", "name", "color", "nodata": true/false } ] }
void CDL_Tool_Base::_Add_Model_Classes(void)
{
	const CSG_MetaData *pClasses = m_Model_Info.Get_Child("classes");

	std::vector<const CSG_MetaData *> Items; _Get_Items(pClasses, "items", Items);

	for(size_t i=0; i<Items.size(); i++)
	{
		const CSG_MetaData *pClass = Items[i];

		long Color = SG_COLOR_BLACK; SG_Color_From_Text(_Get_Content(pClass, "color"), Color);
		
		Add_Classification_Class(
			_Get_Content(pClass, "value").asInt(),
			SG_Translate(_Get_Content(pClass, "name")),
			Color,
			_Get_Content(pClass, "nodata").Cmp("true") == 0
		);
	}
}

//---------------------------------------------------------
std::vector<std::string> CDL_Tool_Base::Get_Requirements(const CSG_String &Variant)
{
	const CSG_MetaData *pNode = &m_Model_Info;

	if( !Variant.is_Empty() )
	{
		const CSG_MetaData *pVariants = m_Model_Info.Get_Child("variants");
		const CSG_MetaData *pVariant  = pVariants ? pVariants->Get_Child(Variant) : NULL;

		if( pVariant && pVariant->Get_Child("requirements") )
		{
			pNode = pVariant;
		}
	}

	std::vector<std::string> Requirements;

	const CSG_MetaData *pList = pNode->Get_Child("requirements");

	for(int i=0; pList && i<pList->Get_Children_Count(); i++)
	{
		if( !pList->Get_Child(i)->Get_Content().is_Empty() )
		{
			Requirements.push_back(to_utf8(pList->Get_Child(i)->Get_Content()));
		}
	}

	return( Requirements );
}

//---------------------------------------------------------
// One block per resource, three lines:
//   <b>Name</b> (size) &middot; license
//   source link (repository/path or URL)
//   small grey: commit for git sources, sha256 for downloads, how it is loaded
CSG_String CDL_Tool_Base::Get_Resources_Description(void)
{
	std::vector<const CSG_MetaData *> Items; _Get_Items(&m_Model_Info, "resources", Items);

	if( Items.empty() )
	{
		return( "" );
	}

	CSG_String HTML = CSG_String::Format("\n<h4>%s</h4>", _TL("Resources"));

	for(size_t i=0; i<Items.size(); i++)
	{
		const CSG_MetaData *pRes = Items[i];

		CSG_String Source   = _Get_Content(pRes, "source"  ), Repo = _Get_Content(pRes, "repo"), Path = _Get_Content(pRes, "path");
		CSG_String Revision = _Get_Content(pRes, "revision"), SHA  = _Get_Content(pRes, "sha256");
		CSG_String License  = _Get_Content(pRes, "license" ), Load = _Get_Content(pRes, "load");
		CSG_String Name     = _Get_Content(pRes, "name"    ), Size = _Get_Content(pRes, "size");

		if( Name.is_Empty() )   // fall back to the kind
		{
			Name = _Get_Content(pRes, "kind");
		}

		//-------------------------------------------------
		// line 1: name (size) &middot; license
		HTML += "<p><b>" + Name + "</b>";

		if( !Size.is_Empty() )
		{
			HTML += " (" + Size + ")";
		}

		if( License.is_Empty() || License.Cmp("NOASSERTION") == 0 )
		{
			HTML += CSG_String::Format(" &middot; <i>%s</i>", _TL("license not stated"));
		}
		else if( License.Find("LicenseRef-") == 0 )   // no SPDX page for those
		{
			HTML += " &middot; " + License;
		}
		else
		{
			HTML += " &middot; <a href=\"https://spdx.org/licenses/" + License + ".html\">" + License + "</a>";
		}

		//-------------------------------------------------
		// line 2: where it comes from
		bool bGit = (Source.Cmp("github") == 0 || Source.Cmp("huggingface") == 0) && !Repo.is_Empty() && !Revision.is_Empty() && !Path.is_Empty();

		// short: platform (linked to the repository at the revision) &rsaquo; file name (linked to the file)
		if( bGit )
		{
			bool bGitHub = Source.Cmp("github") == 0;

			CSG_String Base = bGitHub ? "https://github.com/" + Repo : "https://huggingface.co/" + Repo;

			HTML += "<br><a href=\"" + Base + "/tree/" + Revision + "\">" + (bGitHub ? "GitHub" : "Hugging Face") + "</a>"
			     +  " &rsaquo; <a href=\"" + Base + "/blob/" + Revision + "/" + Path + "\">" + Path.AfterLast('/') + "</a>";
		}
		else
		{
			CSG_String URL = Get_Resource_URL(pRes);

			if( !URL.is_Empty() )   // host &rsaquo; file name
			{
				CSG_String Host = URL.AfterFirst('/').AfterFirst('/').BeforeFirst('/');
				CSG_String File = URL.AfterLast('/');

				HTML += "<br><a href=\"" + URL + "\">" + Host + "</a>";

				if( !File.is_Empty() )
				{
					HTML += " &rsaquo; <a href=\"" + URL + "\">" + File + "</a>";
				}
			}
			else if( Source.Cmp("user") == 0 )
			{
				HTML += CSG_String::Format("<br>%s", _TL("provided by the user"));
			}

			CSG_String Package = _Get_Content(pRes, "managed_by");

			if( !Package.is_Empty() )   // the package downloads it itself
			{
				HTML += CSG_String::Format("<br>%s: %s", _TL("downloaded by the Python package"), Package.c_str());
			}
		}

		//-------------------------------------------------
		// line 3: version and loading, small and grey
		CSG_String Note;

		if( bGit )
		{
			Note = "commit <tt>" + Revision.Left(7) + "</tt>";
		}
		else if( SHA.Length() > 16 )
		{
			Note = "sha256 <tt>" + SHA.Left(8) + "&hellip;" + SHA.Right(8) + "</tt>";
		}

		CSG_String How;

		if     ( Load.Cmp("exec"        ) == 0 ) { How = _TL("runs as Python code"          ); }
		else if( Load.Cmp("remote_code" ) == 0 ) { How = _TL("brings and runs its own code" ); }
		else if( Load.Cmp("pickle"      ) == 0 ) { How = _TL("unpickled, may run code"      ); }
		else if( Load.Cmp("weights_only") == 0 ) { How = _TL("safe loader (weights only)"   ); }

		if( !How.is_Empty() )
		{
			Note += (Note.is_Empty() ? "" : " &middot; ") + How;
		}

		if( !Note.is_Empty() )
		{
			HTML += "<br><font size=\"-1\" color=\"#808080\">" + Note + "</font>";
		}

		HTML += "</p>";
	}

	return( HTML );
}

//---------------------------------------------------------
CSG_Grid * CDL_Tool_Base::Get_On_System(CSG_Grid *pGrid, std::unique_ptr<CSG_Grid> &Resampled, TSG_Grid_Resampling Resampling)
{
	if( !pGrid || pGrid->Get_System() == Get_System() )
	{
		return( pGrid );
	}

	Process_Set_Text(CSG_String::Format("%s: %s", _TL("resampling"), pGrid->Get_Name()));

	Resampled.reset(new CSG_Grid(Get_System(), SG_DATATYPE_Float));

	if( !Resampled->Assign(pGrid, Resampling) )
	{
		Resampled.reset(); return( NULL );
	}

	Resampled->Set_Name(pGrid->Get_Name());

	return( Resampled.get() );
}

//---------------------------------------------------------
void CDL_Tool_Base::Add_Resources_JSON(CSG_MetaData &Params)
{
	std::vector<const CSG_MetaData *> Items; _Get_Items(&m_Model_Info, "resources", Items);

	CSG_MetaData *pResources = NULL;

	for(size_t i=0; i<Items.size(); i++)
	{
		CSG_String ID = _Get_Content(Items[i], "id"), URL = Get_Resource_URL(Items[i]);

		if( !ID.is_Empty() && !URL.is_Empty() )
		{
			if( !pResources )
			{
				pResources = Params.Add_Child("resources");   // object, created only when it gets children
			}

			CSG_MetaData *pResource = pResources->Add_Child(ID);

			Add_JSON(*pResource, "url"   , URL);
			Add_JSON(*pResource, "sha256", _Get_Content(Items[i], "sha256"));   // empty -> null
		}
	}

	if( !pResources )
	{
		Add_JSON(Params, "resources", "");   // null
	}
}

//---------------------------------------------------------
CSG_String CDL_Tool_Base::Get_Resource_URL(const CSG_MetaData *pResource)
{
	CSG_String Source   = _Get_Content(pResource, "source"  );
	CSG_String Repo     = _Get_Content(pResource, "repo"    );
	CSG_String Revision = _Get_Content(pResource, "revision");
	CSG_String Path     = _Get_Content(pResource, "path"    );

	if( Source.Cmp("github") == 0 && !Repo.is_Empty() && !Revision.is_Empty() && !Path.is_Empty() )
	{
		return( "https://raw.githubusercontent.com/" + Repo + "/" + Revision + "/" + Path );
	}

	if( Source.Cmp("huggingface") == 0 && !Repo.is_Empty() && !Revision.is_Empty() && !Path.is_Empty() )
	{
		return( "https://huggingface.co/" + Repo + "/resolve/" + Revision + "/" + Path );
	}

	return( _Get_Content(pResource, "url") );
}

//---------------------------------------------------------
// Array items of pParent's child Key. Works for both ways an array of
// objects may be stored: as children of the array node, or as repeated
// children named Key.
void CDL_Tool_Base::_Get_Items(const CSG_MetaData *pParent, const CSG_String &Key, std::vector<const CSG_MetaData *> &Items)
{
	if( !pParent ) { return; }

	for(int i=0; i<pParent->Get_Children_Count(); i++)
	{
		const CSG_MetaData *pChild = pParent->Get_Child(i);

		if( pChild->Get_Name().Cmp(Key) == 0 )
		{
			if( pChild->Get_Children_Count() > 0 && pChild->Get_Child(0)->Get_Children_Count() > 0 )
			{
				for(int j=0; j<pChild->Get_Children_Count(); j++)   // array node
				{
					Items.push_back(pChild->Get_Child(j));
				}
			}
			else if( pChild->Get_Children_Count() > 0 )              // repeated key, object item
			{
				Items.push_back(pChild);
			}
		}
	}
}

//---------------------------------------------------------
CSG_String CDL_Tool_Base::_Get_Content(const CSG_MetaData *pNode, const CSG_String &Key)
{
	const CSG_MetaData *pChild = pNode ? pNode->Get_Child(Key) : NULL;

	if( !pChild || pChild->Cmp_Property("type", "null") )
	{
		return( "" );
	}

	return( pChild->Get_Content() );
}

//---------------------------------------------------------
void CDL_Tool_Base::Add_Classification_Class( int Value, const CSG_String& Label, DWORD Color, bool bNoData )
{
	if( m_Classes.Get_Field_Count() == 0 && m_Classes.Get_Count() == 0 )
	{
		_Create_Classes_Table();
	}

	CSG_Table_Record *pRecord = m_Classes.Add_Record();

	if( pRecord == NULL ){ return; }

	pRecord->Set_Value(0, Color   );
	pRecord->Set_Value(1, Label   );
	pRecord->Set_Value(2, Value   );
	pRecord->Set_Value(3, bNoData );


	return;
}

CSG_String CDL_Tool_Base::Get_Classes_Description(void)
{
	if( m_Classes.Get_Count() == 0 )
	{
		return( "" );
	}

	CSG_String HTML = CSG_String::Format("\n<h4>%s</h4><table border=\"1\" width=\"100%%\"><tr><th>%s</th><th>%s</th><th>%s</th></tr>", _TL("Classes"), _TL("Class"), _TL("Value"), _TL("Color"));

	for( int i=0; i<m_Classes.Get_Count(); i++ )
	{
		CSG_Table_Record *pClass = m_Classes.Get_Record(i);
		HTML += CSG_String::Format("<tr><td>%s</td><td>%d</td>", pClass->asString(1), pClass->asInt(2)); 
		
		if( pClass->asInt(3) == 1 )
		{
			HTML += CSG_String::Format("<td>%s</td></tr>", _TL("NoData"));
		}
		else
		{
			DWORD Color = pClass->asDWord(0);
			CSG_String Hex = SG_Color_To_Text(Color,true);
			HTML += CSG_String::Format("<td bgcolor=\"%s\"></td></tr>", Hex.c_str());
		}
		
	}

	HTML += "</table>";

	return( HTML );
}

CSG_Table CDL_Tool_Base::Get_Classes_LUT(void)
{
	CSG_Table LUT;
	LUT.Add_Field("Color"      , SG_DATATYPE_Color );
	LUT.Add_Field("Name"       , SG_DATATYPE_String);
	LUT.Add_Field("Description", SG_DATATYPE_String);
	LUT.Add_Field("Minimum"    , SG_DATATYPE_Double);
	LUT.Add_Field("Maximum"    , SG_DATATYPE_Double);
	
	if( m_Classes.Get_Count() == 0 )
	{
		return( LUT );
	}

	for( int i=0; i<m_Classes.Get_Count(); i++ )
	{
		CSG_Table_Record *pClass = m_Classes.Get_Record(i);
		if( pClass->asInt(3) == 0 )
		{
			CSG_Table_Record *pClassLUT = LUT.Add_Record();
			
			pClassLUT->Set_Value(0, pClass->asDWord(0) );
			pClassLUT->Set_Value(1, pClass->asString(1) );
			pClassLUT->Set_Value(2, pClass->asString(1) );
			pClassLUT->Set_Value(3, pClass->asDouble(2) );
			pClassLUT->Set_Value(4, pClass->asDouble(2) );
		}
		
	}

	return( LUT );

}
