// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_delineate_anything.h                             //
//                                                      //
//  SAGA tool: agricultural field boundaries with       //
//  Delineate Anything (YOLO instance segmentation).    //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_delineate_anything_H
#define HEADER_INCLUDED__dl_delineate_anything_H

#include "dl_tool_base.h"


//---------------------------------------------------------
class CDL_Delineate_Anything : public CDL_Tool_Base
{
public:
	CDL_Delineate_Anything(void);


protected:

	virtual int         On_Parameters_Enable    (CSG_Parameters *pParameters, CSG_Parameter *pParameter);

	virtual bool        On_Execute              (void);


private:

	bool                _Vectorize              (CSG_Grid *pFields, CSG_Shapes *pPolygons);

};


#endif // #ifndef HEADER_INCLUDED__dl_delineate_anything_H
