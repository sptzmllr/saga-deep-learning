// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_omnicloudmask.h                                  //
//                                                      //
//  SAGA tool: cloud and cloud shadow mask with         //
//  OmniCloudMask. The Python code is embedded, the     //
//  user only picks red, green and NIR.                 //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_omnicloudmask_H
#define HEADER_INCLUDED__dl_omnicloudmask_H

#include "dl_tool_base.h"


//---------------------------------------------------------
class CDL_OmniCloudMask : public CDL_Tool_Base
{
public:
	CDL_OmniCloudMask(void);


protected:

	virtual bool        On_Execute              (void);


private:

	bool                _Get_Probabilities      (CSG_Grids *pProbabilities);

	void                _Set_Classes_LUT        (CSG_Grid *pClasses);

};


#endif // #ifndef HEADER_INCLUDED__dl_omnicloudmask_H
