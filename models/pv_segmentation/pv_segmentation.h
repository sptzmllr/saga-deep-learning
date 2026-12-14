// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  pv_segmentation.h                                   //
//                                                      //
//  SAGA tool: segmentation of solar photovoltaic       //
//  systems in RGB imagery of 0.1 to 3.2 m (Kleebauer   //
//  et al. 2023). The Python code is embedded.          //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__pv_segmentation_H
#define HEADER_INCLUDED__pv_segmentation_H

#include "dl_tool_base.h"


//---------------------------------------------------------
class CDL_PV_Segmentation : public CDL_Tool_Base
{
public:
	CDL_PV_Segmentation(void);


protected:

	virtual int         On_Parameters_Enable    (CSG_Parameters *pParameters, CSG_Parameter *pParameter);

	virtual bool        On_Execute              (void);

};


#endif // #ifndef HEADER_INCLUDED__pv_segmentation_H
