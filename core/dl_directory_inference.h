// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_directory_inference.h                            //
//                                                      //
//  SAGA tool: runs one of the model tools of this      //
//  library on all scenes found in a directory.         //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_directory_inference_H
#define HEADER_INCLUDED__dl_directory_inference_H

#include <saga_api/saga_api.h>

#include <map>


//---------------------------------------------------------
struct SDI_Less   // CSG_String's operator< is ambiguous for std::map
{
	bool operator () (const CSG_String &a, const CSG_String &b) const { return( a.Cmp(b) < 0 ); }
};

typedef std::map<CSG_String, CSG_String, SDI_Less> TDI_Files;    // input grid identifier -> file
typedef std::map<CSG_String, TDI_Files , SDI_Less> TDI_Scenes;   // scene key -> files


//---------------------------------------------------------
class CDL_Directory_Inference : public CSG_Tool
{
public:
	CDL_Directory_Inference(void);
	virtual ~CDL_Directory_Inference(void);


protected:

	virtual bool            On_Before_Execution     (void);

	virtual int             On_Parameter_Changed    (CSG_Parameters *pParameters, CSG_Parameter *pParameter);
	virtual int             On_Parameters_Enable    (CSG_Parameters *pParameters, CSG_Parameter *pParameter);

	virtual bool            On_Execute              (void);


private:

	CSG_Tool                *m_pTool;               // instance of the selected model tool

	CSG_Strings             m_Inputs, m_Outputs;    // identifiers of its grid inputs and grid (list) outputs

	bool                    m_bSingle;              // single band rasters, last seen value of INPUT_TYPE


	// The dialog works on a copy of the parameters: callbacks must change the
	// set they get. Returns the TOOL_PARAMETERS set for the top level set or
	// for the TOOL_PARAMETERS set itself, NULL otherwise.
	static CSG_Parameters * _Get_Mirror             (CSG_Parameters *pParameters);

	void                    _Fill_Tool_Choice       (void);
	bool                    _Set_Tool               (const CSG_String &ID, CSG_Parameters *pMirror);
	void                    _Del_Tool               (void);

	void                    _Mirror_To_Tool         (CSG_Parameter *pParameter);
	void                    _Mirror_From_Tool       (CSG_Parameters *pMirror);
	void                    _Enable_Files           (CSG_Parameters *pMirror);

	static bool             _Match                  (const CSG_String &Name, const CSG_String &Pattern, CSG_String &Key);

	bool                    _Find_Scenes            (TDI_Scenes &Scenes);
	bool                    _Run_Scene              (const CSG_String &Key, const TDI_Files &Files);

	CSG_Grid *              _Get_Grid               (CSG_Data_Manager &Data, const CSG_String &File, int Band);
	static bool             _Save_Output            (CSG_Parameters *pMirror, const CSG_String &ID);
	bool                    _Save                   (CSG_Grid *pGrid, const CSG_String &Key);

};


#endif // #ifndef HEADER_INCLUDED__dl_directory_inference_H
