// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  galileo.h                                           //
//                                                      //
//  SAGA tool: embeddings of Sentinel-1/2 time series   //
//  with the pretrained Galileo encoder (Tseng et al.   //
//  2025). The Python code is embedded.                 //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__galileo_H
#define HEADER_INCLUDED__galileo_H

#include "dl_tool_base.h"


//---------------------------------------------------------
class CDL_Galileo : public CDL_Tool_Base
{
public:
	CDL_Galileo(void);


protected:

	virtual int         On_Parameters_Enable    (CSG_Parameters *pParameters, CSG_Parameter *pParameter);

	virtual bool        On_Execute              (void);


private:

	bool                _Get_Embeddings         (CSG_Grids *pGrids, int First, int nDims, const CSG_String &Name, int Month = 0, int Step = 0);

};


#endif // #ifndef HEADER_INCLUDED__galileo_H
