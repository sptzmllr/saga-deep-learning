// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_compare.h                                        //
//                                                      //
//  SAGA tool (development): compares results with      //
//  expected results, bit for bit, to a number of       //
//  significant digits or within a distance in ULPs.    //
//  Fails if they differ, so saga_cmd ends with an      //
//  error in the tests.                                 //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_compare_H
#define HEADER_INCLUDED__dl_compare_H

#include <saga_api/saga_api.h>

#include <cstdint>


//---------------------------------------------------------
// comparison of two floating point values, usable on its own
namespace DL_Compare
{
	// float bits as integer, ordered like the floats (negative ones mirrored)
	int64_t     Order       (float  Value);
	int64_t     Order       (double Value);

	// number of representable values between a and b (0 = identical bits)
	uint64_t    ULP_Distance(float  a, float  b);
	uint64_t    ULP_Distance(double a, double b);

	// a and b agree to about 'Digits' significant digits, values close
	// to zero are compared with the absolute tolerance instead
	bool        is_Close    (double a, double b, int Digits, double Abs_Tol);

	// differing bits by part of the number
	struct SBits { int Sign = 0, Exponent = 0, Mantissa = 0; };

	SBits       Bit_Diff    (float  a, float  b);
	SBits       Bit_Diff    (double a, double b);
}


//---------------------------------------------------------
class CDL_Compare : public CSG_Tool
{
public:
	CDL_Compare(void);


protected:

	virtual int         On_Parameters_Enable    (CSG_Parameters *pParameters, CSG_Parameter *pParameter);

	virtual bool        On_Execute              (void);

	virtual CSG_String  Get_MenuPath            (void)  { return( _TL("Deep Learning|Development") ); }

};


#endif // #ifndef HEADER_INCLUDED__dl_compare_H
