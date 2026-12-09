// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_model_run.h                                      //
//                                                      //
//  SAGA tool: runs a Python model script (saga-deep-  //
//  learning protocol)                                  //
//  protocol) on a list of bands via stdin/stdout.      //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_model_run_H
#define HEADER_INCLUDED__dl_model_run_H

#include <saga_api/saga_api.h>


//---------------------------------------------------------
class CDL_Model_Run : public CSG_Tool_Grid
{
public:
	CDL_Model_Run(void);

	virtual CSG_String  Get_MenuPath    (void)  { return( _TL("Deep Learning") ); }


protected:

	virtual bool        On_Execute      (void);

};


#endif // #ifndef HEADER_INCLUDED__dl_model_run_H
