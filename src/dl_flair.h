// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_flair.h                                          //
//                                                      //
//  SAGA tool: land cover from 0.2 m aerial imagery     //
//  with IGN's FLAIR models (U-Net, ResNet-34).         //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_flair_H
#define HEADER_INCLUDED__dl_flair_H

#include "dl_tool_base.h"


//---------------------------------------------------------
class CDL_FLAIR : public CDL_Tool_Base
{
public:
	CDL_FLAIR(void);


protected:

	virtual int         On_Parameters_Enable    (CSG_Parameters *pParameters, CSG_Parameter *pParameter);

	virtual bool        On_Execute              (void);


private:

	void                _Set_Classes_LUT        (CSG_Grid *pClasses);

};


#endif // #ifndef HEADER_INCLUDED__dl_flair_H
