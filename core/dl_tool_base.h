// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_tool_base.h                                      //
//                                                      //
//  Base class for SAGA tools that run an embedded      //
//  Python model script (saga-deep-learning protocol).  //
//  Handles                                             //
//  the Python parameters, grids -> float32 array,      //
//  the round trip and reading the result back into     //
//  grids. A derived tool only declares its bands and   //
//  options, builds a JSON object with the options and  //
//  decides what to do with the result bands.           //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_tool_base_H
#define HEADER_INCLUDED__dl_tool_base_H

#include <saga_api/saga_api.h>

#include "dl_process.h"

#include <memory>
#include <string>
#include <vector>


//---------------------------------------------------------
// Python version for uv environments. The same version for
// all tools lets uv share packages (torch!) between them.
#define DL_PYTHON_VERSION   "3.12"

// One torch for all tools, so uv keeps a single copy (~3 GB with
// CUDA on Linux) and an update is a decision made here, not by the
// day a tool happens to be run first. Empty string: no pin.
#define DL_TORCH_REQUIREMENT "torch>=2.15,<2.16"


//---------------------------------------------------------
// A grid as input band of DL_Run_Model(), rows read on demand.
// bNative: the grid's own data type with raw values; NoData cells keep
// their raw value, JSON (if given) receives the band's description for the
// request: {"dtype", "nodata": [lo, hi] or null, "scale", "offset"}.
// Otherwise (and for types without a numpy counterpart): float32, scaled
// values, NaN = NoData. pGrid has to stay alive until the run has ended.
SDL_Input_Band DL_Input_Band(const CSG_Grid *pGrid, bool bNative, std::string *JSON = NULL);


//---------------------------------------------------------
class CDL_Tool_Base : public CSG_Tool_Grid
{
public:
	CDL_Tool_Base(void) {}

	virtual CSG_String      Get_MenuPath        (void)  { return( _TL("Deep Learning") ); }

	friend SDL_Input_Band   DL_Input_Band       (const CSG_Grid *pGrid, bool bNative, std::string *JSON);


protected:

	// adds node "PYTHON" with RUNNER, EXECUTABLE and (optional) DEVICE
	void                    Add_Python_Parameters   (bool bDevice = true);

	// "cpu", "cuda", "mps" or empty for automatic (-> null with Add_JSON)
	CSG_String              Get_Device              (void);

	// Runs the protocol script plus Script on the grids (protocol 2: each band
	// in its own data type, streamed, see DL_Input_Band()), results are then in
	// m_Header and m_Result.
	// nBands_Expected < 0 accepts any band count. bScaled accepts results on a
	// finer grid (rows and columns times the same integer, see m_Scale and
	// Get_Result_System()). bTorch adds DL_TORCH_REQUIREMENT to the packages.
	// Sets the error message itself.
	bool                    Run_Model               (const char *Script, const std::vector<std::string> &Packages,
	                                                 const std::vector<CSG_Grid *> &Bands, const std::string &Params_JSON,
	                                                 int nBands_Expected = -1, bool bScaled = false, bool bTorch = true);

	// same, with the params built with Add_JSON()
	bool                    Run_Model               (const char *Script, const std::vector<std::string> &Packages,
	                                                 const std::vector<CSG_Grid *> &Bands, const CSG_MetaData &Params,
	                                                 int nBands_Expected = -1, bool bScaled = false, bool bTorch = true);

	// pGrid on the tool's grid system: pGrid itself if it is on it already,
	// otherwise a resampled copy (Float) that Resampled then owns. Lets a tool
	// take inputs of another resolution, e.g. the 20 m bands of Sentinel-2.
	CSG_Grid *              Get_On_System           (CSG_Grid *pGrid, std::unique_ptr<CSG_Grid> &Resampled,
	                                                 TSG_Grid_Resampling Resampling = GRID_RESAMPLING_Bilinear);

	// grid system of the result: the tool's system, or a finer one with the
	// same extent if the model returned a scaled result
	CSG_Grid_System         Get_Result_System       (void);

	// copies result band into pGrid, which must have the result's size (see
	// Get_Result_System()). NaN, the result's NoData value and pGrid's own
	// NoData value become NoData
	bool                    Get_Result              (int Band, CSG_Grid *pGrid);

	CSG_String              Get_Result_Name         (int Band, const CSG_String &Default);

	// vector layers the model sent with send_shapes(), in the order sent;
	// creates pShapes with the layer's name, fields and shapes (map coordinates)
	int                     Get_Result_Shapes_Count (void)  const { return( (int)m_Shapes.size() ); }
	bool                    Get_Result_Shapes       (int Index, CSG_Shapes *pShapes);

	void                    Free_Result             (void);

	static CSG_MetaData * Add_JSON(CSG_MetaData &P, const CSG_String &Key, const CSG_String &Value);  // leer -> null
	static CSG_MetaData * Add_JSON(CSG_MetaData &P, const CSG_String &Key, const char* Value);  // leer -> null
	static CSG_MetaData * Add_JSON(CSG_MetaData &P, const CSG_String &Key, bool   Value);
	static CSG_MetaData * Add_JSON(CSG_MetaData &P, const CSG_String &Key, int    Value);
	static CSG_MetaData * Add_JSON(CSG_MetaData &P, const CSG_String &Key, double Value);   // not finite -> null
	static CSG_MetaData * Add_JSON(CSG_MetaData &P, const CSG_String &Key, const wchar_t *Value) = delete;   // would end up as bool

	// array node, add the items with Add_JSON(*pArray, "item", ...)
	static CSG_MetaData * Add_JSON_Array(CSG_MetaData &P, const CSG_String &Key);

	// model description, the embedded models/<name>/<name>.json (UTF-8):
	// adds its references (Add_Reference) and classes (Add_Classification_Class),
	// the whole description stays available with Get_Model_Info().
	// Returns false if the JSON can not be parsed.
	bool                    Set_Model_Info          (const char *JSON);
	const CSG_MetaData &    Get_Model_Info          (void) const { return( m_Model_Info ); }

	// Python packages of the model description: "requirements" of the variant
	// ("variants": { "<Variant>": { "requirements": [...] } }) if it has its
	// own, otherwise the top level "requirements"
	std::vector<std::string> Get_Requirements       (const CSG_String &Variant = "");

	// HTML list of the resources of the model description (h4 "Resources"),
	// for Add_Dynamic_Description(). Empty if there are none.
	CSG_String              Get_Resources_Description(void);

	// adds "resources" to the model parameters: { "<id>": { "url", "sha256" } }
	// for each resource of the model description, read with resource() in Python
	void                    Add_Resources_JSON      (CSG_MetaData &Params);

	// download URL of a resource: source "github" / "huggingface" (repo,
	// revision, path) or "url" (url)
	static CSG_String       Get_Resource_URL        (const CSG_MetaData *pResource);

	void Add_Classification_Class( int Value, const CSG_String& Label, DWORD Color, bool bNoData = false );
	CSG_String 				Get_Classes_Description(void);
	CSG_Table 				Get_Classes_LUT(void);

	static std::string      to_utf8                 (const CSG_String  &s);
	static CSG_String       from_utf8               (const std::string &s);
	static std::string      to_JSON                 (double d);


	SDL_Result_Header       m_Header;

	std::vector<char>       m_Result;

	std::vector<std::vector<char>> m_Shapes;        // 'V' frames

	int                     m_Scale = 1;   // result cells per input cell along each axis

private:

	CSG_MetaData m_Model_Info;

	void                    _Add_Model_References   (void);
	void                    _Add_Model_Classes      (void);

	static void             _Get_Items              (const CSG_MetaData *pParent, const CSG_String &Key, std::vector<const CSG_MetaData *> &Items);
	static CSG_String       _Get_Content            (const CSG_MetaData *pNode, const CSG_String &Key);

	CSG_Table m_Classes;
	
	void _Create_Classes_Table(void)
	{
		m_Classes.Add_Field("Color"      , SG_DATATYPE_Color );
		m_Classes.Add_Field("Name"       , SG_DATATYPE_String);
		//m_Classes.Add_Field("Description", SG_DATATYPE_String);
		//m_Classes.Add_Field("Minimum"    , SG_DATATYPE_Double);
		//m_Classes.Add_Field("Maximum"    , SG_DATATYPE_Double);
		m_Classes.Add_Field("Value"    , SG_DATATYPE_Int);
		m_Classes.Add_Field("NoData"     , SG_DATATYPE_Bit   );
	}

};


#endif // #ifndef HEADER_INCLUDED__dl_tool_base_H
