// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dynamic_world.h                                     //
//                                                      //
//  SAGA tool: land use and land cover from Sentinel-2  //
//  L1C with Google's Dynamic World model (PyTorch      //
//  port). The Python code is embedded.                 //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dynamic_world_H
#define HEADER_INCLUDED__dynamic_world_H

#include "dl_tool_base.h"


//---------------------------------------------------------
class CDL_Dynamic_World : public CDL_Tool_Base
{
public:
	CDL_Dynamic_World(void);


protected:

	virtual int         On_Parameters_Enable    (CSG_Parameters *pParameters, CSG_Parameter *pParameter);

	virtual bool        On_Execute              (void);


private:

	void                _Set_Classes_LUT        (CSG_Grid *pClasses);

	bool 				_Get_Probabilities		(CSG_Grids *pProbabilities);

};


#endif // #ifndef HEADER_INCLUDED__dynamic_world_H
