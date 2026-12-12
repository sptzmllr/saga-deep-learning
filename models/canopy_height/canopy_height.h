// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  canopy_height.h                                     //
//                                                      //
//  SAGA tool: canopy height from very high resolution  //
//  RGB imagery with Meta's canopy height model. The    //
//  Python code is embedded.                            //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__canopy_height_H
#define HEADER_INCLUDED__canopy_height_H

#include "dl_tool_base.h"


//---------------------------------------------------------
class CDL_Canopy_Height : public CDL_Tool_Base
{
public:
	CDL_Canopy_Height(void);


protected:

	virtual int         On_Parameters_Enable    (CSG_Parameters *pParameters, CSG_Parameter *pParameter);

	virtual bool        On_Execute              (void);

};


#endif // #ifndef HEADER_INCLUDED__canopy_height_H
