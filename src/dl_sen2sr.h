// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_sen2sr.h                                         //
//                                                      //
//  SAGA tool: Sentinel-2 super-resolution to 2.5 m     //
//  with SEN2SR (ESA OpenSR).                           //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_sen2sr_H
#define HEADER_INCLUDED__dl_sen2sr_H

#include "dl_tool_base.h"


//---------------------------------------------------------
class CDL_SEN2SR : public CDL_Tool_Base
{
public:
	CDL_SEN2SR(void);


protected:

	virtual int         On_Parameters_Enable    (CSG_Parameters *pParameters, CSG_Parameter *pParameter);

	virtual bool        On_Execute              (void);

};


#endif // #ifndef HEADER_INCLUDED__dl_sen2sr_H
