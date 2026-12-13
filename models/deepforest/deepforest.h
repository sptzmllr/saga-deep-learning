// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  deepforest.h                                        //
//                                                      //
//  SAGA tool: tree crown detection in high resolution  //
//  RGB imagery with DeepForest. The Python code is     //
//  embedded.                                           //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__deepforest_H
#define HEADER_INCLUDED__deepforest_H

#include "dl_tool_base.h"


//---------------------------------------------------------
class CDL_DeepForest : public CDL_Tool_Base
{
public:
	CDL_DeepForest(void);


protected:

	virtual int         On_Parameters_Enable    (CSG_Parameters *pParameters, CSG_Parameter *pParameter);

	virtual bool        On_Execute              (void);

};


#endif // #ifndef HEADER_INCLUDED__deepforest_H
