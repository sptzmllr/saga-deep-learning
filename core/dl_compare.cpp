// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_compare.cpp                                      //
//                                                      //
//////////////////////////////////////////////////////////

#include "dl_compare.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>


///////////////////////////////////////////////////////////
//                                                       //
//  value comparison                                     //
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
int64_t DL_Compare::Order(float Value)
{
	int32_t i; std::memcpy(&i, &Value, sizeof(i));

	return( i < 0 ? (int64_t)(std::numeric_limits<int32_t>::min)() - i : (int64_t)i );
}

int64_t DL_Compare::Order(double Value)
{
	int64_t i; std::memcpy(&i, &Value, sizeof(i));

	return( i < 0 ? (std::numeric_limits<int64_t>::min)() - i : i );
}

//---------------------------------------------------------
uint64_t DL_Compare::ULP_Distance(float a, float b)
{
	int64_t A = Order(a), B = Order(b);

	return( A > B ? (uint64_t)(A - B) : (uint64_t)(B - A) );
}

uint64_t DL_Compare::ULP_Distance(double a, double b)
{
	int64_t A = Order(a), B = Order(b);   // differences of opposite signs may exceed int64, uint64 holds them

	return( A > B ? (uint64_t)A - (uint64_t)B : (uint64_t)B - (uint64_t)A );
}

//---------------------------------------------------------
bool DL_Compare::is_Close(double a, double b, int Digits, double Abs_Tol)
{
	if( std::isnan(a) || std::isnan(b) )
	{
		return( std::isnan(a) && std::isnan(b) );
	}

	if( a == b )   // also equal infinities
	{
		return( true );
	}

	double Rel_Tol = std::pow(10., -Digits);

	return( std::fabs(a - b) <= Abs_Tol + Rel_Tol * (std::max)(std::fabs(a), std::fabs(b)) );
}

//---------------------------------------------------------
DL_Compare::SBits DL_Compare::Bit_Diff(float a, float b)
{
	uint32_t x, y; std::memcpy(&x, &a, 4); std::memcpy(&y, &b, 4); uint32_t d = x ^ y;

	SBits Bits; for(int i=0; i<32; i++) if( d & (1u << i) )
	{
		if( i == 31 ) Bits.Sign++; else if( i >= 23 ) Bits.Exponent++; else Bits.Mantissa++;
	}

	return( Bits );
}

DL_Compare::SBits DL_Compare::Bit_Diff(double a, double b)
{
	uint64_t x, y; std::memcpy(&x, &a, 8); std::memcpy(&y, &b, 8); uint64_t d = x ^ y;

	SBits Bits; for(int i=0; i<64; i++) if( d & ((uint64_t)1 << i) )
	{
		if( i == 63 ) Bits.Sign++; else if( i >= 52 ) Bits.Exponent++; else Bits.Mantissa++;
	}

	return( Bits );
}


///////////////////////////////////////////////////////////
//                                                       //
//  tool                                                 //
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
enum { MODE_EXACT = 0, MODE_DIGITS, MODE_ULP };

enum   // report fields
{
	F_BAND = 0, F_NAME, F_TYPE, F_CELLS, F_IDENTICAL, F_DIFFERENT, F_NODATA,
	F_MAX_ABS, F_MAX_REL, F_MAX_ULP,
	F_ULP_1, F_ULP_2_4, F_ULP_5_16, F_ULP_17_256, F_ULP_MORE,
	F_MANTISSA, F_EXPONENT, F_SIGN, F_FAILED
};

//---------------------------------------------------------
CDL_Compare::CDL_Compare(void)
{
	Set_Name		(_TL("Compare Results"));

	Set_Author		("J. Spitzmueller (c) 2026");

	Set_Description	(_TW(
		"Development tool: compares results with expected results, grid by grid and cell by cell. "
		"Meant for tests with saga_cmd: the tool fails if the results differ beyond what is "
		"allowed, so saga_cmd ends with an error.\n"
		"\n"
		"Integer grids (classes, IDs) are always compared exactly. Floating point grids are "
		"compared\n"
		"- exactly: bit identical,\n"
		"- to a number of significant digits: |a - b| <= absolute tolerance + 10^-digits * max(|a|, |b|), "
		"or\n"
		"- within a distance in ULPs (units in the last place): the number of representable values "
		"between a and b, 0 for identical bits, 1 for neighbouring values.\n"
		"\n"
		"NoData has to be the same in both. The report lists per grid the number of differing cells, "
		"the largest absolute and relative differences and ULP distances, how the ULP distances are "
		"distributed, and how many differing values differ only in the mantissa (rounding) or also in "
		"the exponent or sign. Exponent and sign are counted only for values beyond the tolerance: "
		"a value close to zero or to a power of two changes them with a tiny difference. "
		"The first differing cells are listed in the messages.\n"
		"\n"
		"Results of different machines are rarely bit identical: summation order, threads, the CPU's "
		"vector instructions and library versions change the last bits."
	));

	//-----------------------------------------------------
	Parameters.Add_Grid_List("",
		"RESULT"     , _TL("Results"),
		_TL("Grids or grid collections, in the same order as the expected ones."),
		PARAMETER_INPUT, false
	);

	Parameters.Add_Grid_List("",
		"EXPECTED"   , _TL("Expected Results"),
		_TL(""),
		PARAMETER_INPUT, false
	);

	Parameters.Add_Table("",
		"REPORT"     , _TL("Report"),
		_TL("One record per grid."),
		PARAMETER_OUTPUT_OPTIONAL
	);

	Parameters.Add_FilePath("",
		"REPORT_FILE", _TL("Report File"),
		_TL("Saves the report as table (e.g. *.csv, *.txt), also when the comparison fails. Outputs of a failed tool are not saved by saga_cmd, this file is."),
		CSG_String::Format("%s (*.csv)|*.csv|%s (*.txt)|*.txt|%s|*.*",
			_TL("Comma Separated Values"), _TL("Text"), _TL("All Files")
		), NULL, true
	);

	//-----------------------------------------------------
	Parameters.Add_Choice("",
		"MODE"       , _TL("Floating Point Values"),
		_TL("Integer grids are always compared exactly."),
		CSG_String::Format("%s|%s|%s",
			_TL("bit identical"),
			_TL("significant digits"),
			_TL("ULP distance")
		), 0
	);

	Parameters.Add_Int("MODE",
		"DIGITS"     , _TL("Significant Digits"),
		_TL("float32 has about 7, float64 about 16."),
		6, 1, true, 17, true
	);

	Parameters.Add_Double("MODE",
		"ABS_TOL"    , _TL("Absolute Tolerance"),
		_TL("For values close to zero, where relative differences become meaningless."),
		0., 0., true
	);

	Parameters.Add_Int("MODE",
		"MAX_ULP"    , _TL("Maximum ULP Distance"),
		_TL(""),
		0, 0, true
	);

	Parameters.Add_Int("",
		"LIST"       , _TL("List Differences"),
		_TL("Number of differing cells listed in the messages."),
		10, 0, true
	);
}

//---------------------------------------------------------
int CDL_Compare::On_Parameters_Enable(CSG_Parameters *pParameters, CSG_Parameter *pParameter)
{
	if( pParameter->Cmp_Identifier("MODE") )
	{
		pParameters->Set_Enabled("DIGITS" , pParameter->asInt() == MODE_DIGITS);
		pParameters->Set_Enabled("ABS_TOL", pParameter->asInt() == MODE_DIGITS);
		pParameters->Set_Enabled("MAX_ULP", pParameter->asInt() == MODE_ULP   );
	}

	return( CSG_Tool::On_Parameters_Enable(pParameters, pParameter) );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
static bool DL_is_Integer(TSG_Data_Type Type)
{
	switch( Type )
	{
	case SG_DATATYPE_Bit  : case SG_DATATYPE_Byte : case SG_DATATYPE_Char : case SG_DATATYPE_Word:
	case SG_DATATYPE_Short: case SG_DATATYPE_DWord: case SG_DATATYPE_Int  : case SG_DATATYPE_ULong:
	case SG_DATATYPE_Long : return( true );
	default               : return( false );
	}
}

//---------------------------------------------------------
bool CDL_Compare::On_Execute(void)
{
	CSG_Parameter_Grid_List *pResults  = Parameters("RESULT"  )->asGridList();
	CSG_Parameter_Grid_List *pExpected = Parameters("EXPECTED")->asGridList();

	if( pResults->Get_Grid_Count() != pExpected->Get_Grid_Count() )
	{
		Error_Fmt("%s: %d / %d", _TL("different number of grids"), pResults->Get_Grid_Count(), pExpected->Get_Grid_Count());

		return( false );
	}

	int    Mode    = Parameters("MODE"   )->asInt   ();
	int    Digits  = Parameters("DIGITS" )->asInt   ();
	double Abs_Tol = Parameters("ABS_TOL")->asDouble();
	int    Max_ULP = Parameters("MAX_ULP")->asInt   ();
	int    nList   = Parameters("LIST"   )->asInt   ();

	//-----------------------------------------------------
	CSG_Table *pReport = Parameters("REPORT")->asTable(), Report;

	if( !pReport ) { pReport = &Report; }

	pReport->Destroy(); pReport->Set_Name(_TL("Comparison"));

	pReport->Add_Field("BAND"      , SG_DATATYPE_Int   );
	pReport->Add_Field("NAME"      , SG_DATATYPE_String);
	pReport->Add_Field("TYPE"      , SG_DATATYPE_String);
	pReport->Add_Field("CELLS"     , SG_DATATYPE_Long  );
	pReport->Add_Field("IDENTICAL" , SG_DATATYPE_Long  );   // bit identical or same NoData
	pReport->Add_Field("DIFFERENT" , SG_DATATYPE_Long  );   // any difference in value
	pReport->Add_Field("NODATA"    , SG_DATATYPE_Long  );   // NoData in one only
	pReport->Add_Field("MAX_ABS"   , SG_DATATYPE_String);   // strings in scientific notation, the table
	pReport->Add_Field("MAX_REL"   , SG_DATATYPE_String);   // files would cut doubles to 6 decimals
	pReport->Add_Field("MAX_ULP"   , SG_DATATYPE_String);   // ULP distances of float64 can exceed int64
	pReport->Add_Field("ULP_1"     , SG_DATATYPE_Long  );
	pReport->Add_Field("ULP_2_4"   , SG_DATATYPE_Long  );
	pReport->Add_Field("ULP_5_16"  , SG_DATATYPE_Long  );
	pReport->Add_Field("ULP_17_256", SG_DATATYPE_Long  );
	pReport->Add_Field("ULP_MORE"  , SG_DATATYPE_Long  );
	pReport->Add_Field("MANTISSA"  , SG_DATATYPE_Long  );   // differing values with differences in the mantissa only
	pReport->Add_Field("EXPONENT"  , SG_DATATYPE_Long  );   // ... also in the exponent, counted only beyond the tolerance
	pReport->Add_Field("SIGN"      , SG_DATATYPE_Long  );   // ... in the sign, counted only beyond the tolerance
	pReport->Add_Field("FAILED"    , SG_DATATYPE_Long  );   // differences beyond what is allowed

	//-----------------------------------------------------
	sLong nFailed_Total = 0; int nListed = 0;

	for(int i=0; i<pResults->Get_Grid_Count() && Process_Get_Okay(); i++)
	{
		CSG_Grid *pA = pResults->Get_Grid(i), *pB = pExpected->Get_Grid(i);

		CSG_Table_Record &Record = *pReport->Add_Record();

		Record.Set_Value(F_BAND, i + 1);
		Record.Set_Value(F_NAME, pA->Get_Name());

		if( !pA->Get_System().is_Equal(pB->Get_System()) )
		{
			Message_Fmt("\n%d %s: %s", i + 1, pA->Get_Name(), _TL("different grid systems"));

			Record.Set_Value(F_TYPE, "system"); Record.Set_Value(F_FAILED, (double)pA->Get_NCells()); nFailed_Total += pA->Get_NCells();

			continue;
		}

		bool bInteger = DL_is_Integer(pA->Get_Type()) && DL_is_Integer(pB->Get_Type());
		bool bFloat   = pA->Get_Type() == SG_DATATYPE_Float && pB->Get_Type() == SG_DATATYPE_Float;   // ULPs in float32, otherwise float64

		Record.Set_Value(F_TYPE, bInteger ? "integer" : bFloat ? "float32" : "float64");

		sLong nIdentical = 0, nDifferent = 0, nNoData = 0, nFailed = 0, nULP[5] = { 0, 0, 0, 0, 0 }, nMantissa = 0, nExponent = 0, nSign = 0;

		double Max_Abs = 0., Max_Rel = 0., Max_ULP_Found = 0.;

		for(int y=0; y<pA->Get_NY() && Set_Progress(y, pA->Get_NY()); y++)
		{
			for(int x=0; x<pA->Get_NX(); x++)
			{
				bool bA = pA->is_NoData(x, y), bB = pB->is_NoData(x, y);

				if( bA || bB )
				{
					if( bA && bB ) { nIdentical++; continue; }

					nNoData++; nFailed++;

					if( nListed++ < nList )
					{
						Message_Fmt("\n%d %s [%d, %d]: %s", i + 1, pA->Get_Name(), x, y, bA ? _TL("NoData in result only") : _TL("NoData in expected only"));
					}

					continue;
				}

				double a = pA->asDouble(x, y), b = pB->asDouble(x, y);

				uint64_t ULP = bFloat ? DL_Compare::ULP_Distance((float)a, (float)b) : DL_Compare::ULP_Distance(a, b);

				if( ULP == 0 ) { nIdentical++; continue; }

				//-----------------------------------------
				nDifferent++;

				double Abs = std::fabs(a - b), Rel = Abs / (std::max)(std::fabs(a), std::fabs(b));

				Max_Abs = (std::max)(Max_Abs, Abs); Max_Rel = (std::max)(Max_Rel, Rel); Max_ULP_Found = (std::max)(Max_ULP_Found, (double)ULP);

				nULP[ULP <= 1 ? 0 : ULP <= 4 ? 1 : ULP <= 16 ? 2 : ULP <= 256 ? 3 : 4]++;

				bool bFail = bInteger
					|| Mode == MODE_EXACT
					|| (Mode == MODE_DIGITS && !DL_Compare::is_Close(a, b, Digits, Abs_Tol))
					|| (Mode == MODE_ULP    && ULP > (uint64_t)Max_ULP);

				// a value crossing zero or a power of two changes sign or exponent with
				// a tiny difference, so these count only where the difference fails
				DL_Compare::SBits Bits = bFloat ? DL_Compare::Bit_Diff((float)a, (float)b) : DL_Compare::Bit_Diff(a, b);

				if     ( !Bits.Sign && !Bits.Exponent ) { nMantissa++; }
				else if( bFail && Bits.Sign           ) { nSign    ++; }
				else if( bFail                        ) { nExponent++; }

				if( bFail )
				{
					nFailed++;

					if( nListed++ < nList )
					{
						Message_Fmt("\n%d %s [%d, %d]: %.*g / %.*g, %s %.0f, %s %d/%d/%d",
							i + 1, pA->Get_Name(), x, y, 17, a, 17, b, SG_T("ULP"), (double)ULP,
							_TL("differing bits (sign/exponent/mantissa)"), Bits.Sign, Bits.Exponent, Bits.Mantissa
						);
					}
				}
			}
		}

		//-------------------------------------------------
		Record.Set_Value(F_CELLS     , (double)pA->Get_NCells());
		Record.Set_Value(F_IDENTICAL , (double)nIdentical      );
		Record.Set_Value(F_DIFFERENT , (double)nDifferent      );
		Record.Set_Value(F_NODATA    , (double)nNoData         );
		Record.Set_Value(F_MAX_ABS   , CSG_String::Format("%.4e", Max_Abs      ));
		Record.Set_Value(F_MAX_REL   , CSG_String::Format("%.4e", Max_Rel      ));
		Record.Set_Value(F_MAX_ULP   , CSG_String::Format("%.0f", Max_ULP_Found));
		Record.Set_Value(F_ULP_1     , (double)nULP[0]         );
		Record.Set_Value(F_ULP_2_4   , (double)nULP[1]         );
		Record.Set_Value(F_ULP_5_16  , (double)nULP[2]         );
		Record.Set_Value(F_ULP_17_256, (double)nULP[3]         );
		Record.Set_Value(F_ULP_MORE  , (double)nULP[4]         );
		Record.Set_Value(F_MANTISSA  , (double)nMantissa       );
		Record.Set_Value(F_EXPONENT  , (double)nExponent       );
		Record.Set_Value(F_SIGN      , (double)nSign           );
		Record.Set_Value(F_FAILED    , (double)nFailed         );

		nFailed_Total += nFailed;
	}

	//-----------------------------------------------------
	// summary: one line per grid with differences, then the verdict
	sLong nCells = 0, nIdentical = 0, nDifferent = 0;

	for(sLong i=0; i<pReport->Get_Count(); i++)
	{
		CSG_Table_Record &r = *pReport->Get_Record(i);

		nCells += r.asLong(F_CELLS); nIdentical += r.asLong(F_IDENTICAL); nDifferent += r.asLong(F_DIFFERENT) + r.asLong(F_NODATA);

		if( r.asLong(F_DIFFERENT) + r.asLong(F_NODATA) > 0 || CSG_String(r.asString(F_TYPE)).Cmp("system") == 0 )
		{
			Message_Fmt("\n%d %s (%s): %lld %s, NoData %lld, max. abs. %s, rel. %s, ULP %s [1: %lld, 2-4: %lld, 5-16: %lld, 17-256: %lld, more: %lld], %s %lld/%lld/%lld, %s %lld",
				r.asInt(F_BAND), r.asString(F_NAME), r.asString(F_TYPE),
				(long long)r.asLong(F_DIFFERENT), _TL("different"), (long long)r.asLong(F_NODATA),
				r.asString(F_MAX_ABS), r.asString(F_MAX_REL), r.asString(F_MAX_ULP),
				(long long)r.asLong(F_ULP_1), (long long)r.asLong(F_ULP_2_4), (long long)r.asLong(F_ULP_5_16), (long long)r.asLong(F_ULP_17_256), (long long)r.asLong(F_ULP_MORE),
				_TL("mantissa/exponent/sign (beyond tolerance)"), (long long)r.asLong(F_MANTISSA), (long long)r.asLong(F_EXPONENT), (long long)r.asLong(F_SIGN),
				_TL("failed"), (long long)r.asLong(F_FAILED)
			);
		}
	}

	Message_Fmt("\n%s: %d %s, %lld %s, %lld %s (%.4f %%), %lld %s, %lld %s\n",
		_TL("compared"), pResults->Get_Grid_Count(), _TL("grids"), (long long)nCells, _TL("cells"),
		(long long)nIdentical, _TL("identical"), nCells > 0 ? 100. * nIdentical / nCells : 0.,
		(long long)nDifferent, _TL("different"), (long long)nFailed_Total, _TL("beyond the tolerance")
	);

	CSG_String File = Parameters("REPORT_FILE")->asString();

	if( !File.is_Empty() && !pReport->Save(File) )
	{
		Message_Fmt("\n%s: %s", _TL("failed to save the report"), File.c_str());
	}

	if( nFailed_Total > 0 )
	{
		Error_Fmt("%s: %lld %s", _TL("results differ"), (long long)nFailed_Total, _TL("cells beyond the tolerance"));

		return( false );
	}

	Message_Add(_TL("results match"));

	return( true );
}
