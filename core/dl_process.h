// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_process.h                                        //
//                                                      //
//  Child process with stdin/stdout/stderr pipes plus   //
//  the saga-deep-learning frame protocol. Independent //
//  of SAGA, so                                         //
//  it can be tested on its own.                        //
//                                                      //
//////////////////////////////////////////////////////////

#ifndef HEADER_INCLUDED__dl_process_H
#define HEADER_INCLUDED__dl_process_H

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif


//---------------------------------------------------------
class CDL_Process
{
public:
	CDL_Process(void);
	virtual ~CDL_Process(void);

	// Args[0] = executable, full path recommended (a bare name is searched in PATH)
	bool                Start       (const std::vector<std::string> &Args);

	// Write() and Close_Stdin() may run in their own thread while another
	// thread reads. Write errors go to Get_Write_Error(), not Get_Error().
	bool                Write       (const void *Data, size_t Size);
	void                Close_Stdin (void);

	bool                Read        (      void *Data, size_t Size);

	// true as soon as stdout has data or was closed (Read() then tells which),
	// false after Timeout_ms without either
	bool                Wait_Readable(int Timeout_ms);

	void                Kill        (void);
	int                 Wait        (void);    // exit code, -1 on failure

	std::string         Get_Stderr  (void);    // everything the child wrote to stderr so far
	const std::string & Get_Error   (void) const { return m_Error; }
	const std::string & Get_Write_Error(void) const { return m_Write_Error; }

	// stderr split into lines ('\n' or '\r'), collected while Collect_Lines(true)
	void                Collect_Lines(bool bCollect);
	bool                Pop_Lines   (std::vector<std::string> &Lines);

	//-----------------------------------------------------
	// saga-deep-learning frames: [1 byte type][uint64 little endian length][payload]
	bool                Send_Frame  (char Type, const void *Data, uint64_t Size);
	bool                Send_Frame_Header(char Type, uint64_t Size);   // payload follows with Write()
	bool                Read_Frame_Header(char &Type, uint64_t &Size);
	bool                Read_Text   (uint64_t Size, std::string &Text);


private:

	std::string         m_Error, m_Write_Error, m_Stderr, m_Line;
	std::deque<std::string> m_Lines;
	std::mutex          m_Stderr_Lock;
	std::thread         m_Stderr_Thread;
	std::atomic<bool>   m_bCollect_Lines;
	bool                m_bRunning;

#ifdef _WIN32
	HANDLE              m_hProcess, m_hJob, m_hIn, m_hOut, m_hErr;
#else
	int                 m_Pid, m_In, m_Out, m_Err;
#endif

	void                _Read_Stderr(void);
	void                _Add_Stderr (const char *Buffer, size_t n);
	void                _Close      (void);
};


//---------------------------------------------------------
// result header ('H' frame from Python), plain text "key value" lines
struct SDL_Result_Header
{
	int                      nBands = 0, nRows = 0, nCols = 0;
	std::string              Type;          // uint8, int16, uint16, int32, float32, float64
	size_t                   Type_Size = 0;
	char                     Code = 0;      // set by Parse(), used by Get_Value()
	bool                     bNoData = false;
	double                   NoData = 0.;   // may be NaN
	std::vector<std::string> Names;

	bool                     Parse      (const std::string &Text, std::string &Error);
	double                   Get_Value  (const void *Data, size_t i) const;
};


//---------------------------------------------------------
// uv's output when stderr is not a terminal: first one line
// "Downloading <name> (<size>)" per larger package, then
// " Downloaded <name>" each. Parse() returns the percentage
// of downloaded bytes, or -1 for lines without progress.
class CDL_UV_Progress
{
public:
	double                   Parse      (const std::string &Line);

private:
	double                   m_Total = 0., m_Done = 0.;
	std::map<std::string, double> m_Sizes;
};


//---------------------------------------------------------
// command line that runs inline Python code ('python -c'). With uv the packages are
// installed into a cached environment on the first run, the code itself never touches
// the disk. Executable may be empty, then 'uv' or 'python' is searched in PATH.
std::vector<std::string> DL_Python_Command(
	bool                                        bUV,
	const std::string                          &Executable,
	const std::string                          &Python_Version,   // uv only, e.g. "3.12"
	const std::vector<std::string>             &Packages,         // uv only, e.g. "omnicloudmask>=1.8"
	const std::string                          &Code
);


//---------------------------------------------------------
// All callbacks are called from the thread that calls DL_Run_Model().
struct SDL_Callbacks
{
	// 'L' frames from the model
	std::function<void(const std::string &)>         Log;

	// 'P' frames from the model, percent. Return false to cancel.
	std::function<bool(double)>                      Progress;

	// 'V' frames from the model: a vector layer (see send_shapes() in
	// dl_protocol.py), raw payload
	std::function<void(std::vector<char> &)>         Shapes;

	// stderr lines before the model's first frame, i.e. uv preparing the
	// environment. Percent of downloaded bytes, -1 if the line has none.
	std::function<void(const std::string &, double)> Setup;

	// called about five times per second while waiting. Return false to cancel.
	std::function<bool(void)>                        Idle;
};


//---------------------------------------------------------
// Input of a model run. It is not copied into a buffer: the
// writer thread asks each band for its rows (row 0 = north)
// and streams them into the pipe, a few rows at a time.
struct SDL_Input_Band
{
	std::string              Type;          // numpy name: uint8, int8, uint16, ..., float32, float64
	size_t                   Type_Size = 0;

	// fills Buffer with the nCols values of Row (0 = north), little endian;
	// called from the writer thread
	std::function<void(int Row, char *Buffer)> Get_Row;
};

struct SDL_Input
{
	int                      nRows = 0, nCols = 0;

	// false (protocol 2): one 'D' frame per band
	// true  (protocol 1): all bands in one 'D' frame
	bool                     bOne_Frame = false;

	std::vector<SDL_Input_Band> Bands;
};


//---------------------------------------------------------
// complete round trip: start Cmd, send request header (JSON) and the input
// bands (from a second thread, so the caller stays responsive while uv
// installs), receive setup lines, log/progress messages and the result.
bool DL_Run_Model(
	const std::vector<std::string>             &Cmd,
	const std::string                          &Request_JSON,
	const SDL_Input                            &Input,
	SDL_Result_Header                          &Header,
	std::vector<char>                          &Result,
	const SDL_Callbacks                        &Callbacks,
	std::string                                &Error
);


#endif // #ifndef HEADER_INCLUDED__dl_process_H
