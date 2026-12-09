// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_tofmapper.h                                      //
//                                                      //
//  SAGA tool: trees outside forest from aerial RGB     //
//  with TOFMapper's FT-UNetFormer.                     //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_tofmapper_H
#define HEADER_INCLUDED__dl_tofmapper_H

#include "dl_tool_base.h"


//---------------------------------------------------------
class CDL_TOFMapper : public CDL_Tool_Base
{
public:
	CDL_TOFMapper(void);


protected:

	virtual int         On_Parameters_Enable    (CSG_Parameters *pParameters, CSG_Parameter *pParameter);

	virtual bool        On_Execute              (void);


private:

	void                _Set_Classes_LUT        (CSG_Grid *pClasses);

};


#endif // #ifndef HEADER_INCLUDED__dl_tofmapper_H
