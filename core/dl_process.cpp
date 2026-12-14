// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 J. Spitzmueller

//////////////////////////////////////////////////////////
//                                                      //
//  dl_process.cpp                                      //
//                                                      //
//////////////////////////////////////////////////////////

#include "dl_process.h"

#include <algorithm>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>

#ifndef _WIN32
#include <cerrno>
#include <csignal>
#include <ctime>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif


//---------------------------------------------------------
static const size_t CHUNK = (size_t)1 << 26;   // 64 MB per read/write call


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
CDL_Process::CDL_Process(void)
{
	m_bRunning = false; m_bCollect_Lines = false;

#ifdef _WIN32
	m_hProcess = m_hJob = m_hIn = m_hOut = m_hErr = NULL;
#else
	m_Pid = -1; m_In = m_Out = m_Err = -1;
#endif
}

//---------------------------------------------------------
CDL_Process::~CDL_Process(void)
{
	if( m_bRunning )
	{
		Kill(); Wait();
	}

	_Close();
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

#ifdef _WIN32

//---------------------------------------------------------
static std::wstring to_wide(const std::string &s)
{
	if( s.empty() ) { return std::wstring(); }

	int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), NULL, 0);
	std::wstring w(n, L'\0');
	MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);

	return( w );
}

//---------------------------------------------------------
// quoting rules of CommandLineToArgvW / the MSVC runtime
static std::wstring quote_arg(const std::wstring &a)
{
	if( !a.empty() && a.find_first_of(L" \t\n\v\"") == std::wstring::npos )
	{
		return( a );
	}

	std::wstring q = L"\"";

	for(size_t i=0; ; i++)
	{
		size_t nBackslash = 0;

		while( i < a.size() && a[i] == L'\\' ) { i++; nBackslash++; }

		if( i == a.size() )
		{
			q.append(nBackslash * 2, L'\\'); break;
		}
		else if( a[i] == L'"' )
		{
			q.append(nBackslash * 2 + 1, L'\\'); q.push_back(L'"');
		}
		else
		{
			q.append(nBackslash, L'\\'); q.push_back(a[i]);
		}
	}

	return( q + L"\"" );
}

//---------------------------------------------------------
bool CDL_Process::Start(const std::vector<std::string> &Args)
{
	if( m_bRunning || Args.empty() ) { m_Error = "process already running or no command"; return( false ); }

	SECURITY_ATTRIBUTES sa = { sizeof(sa), NULL, TRUE };   // inheritable

	HANDLE hIn_R, hIn_W, hOut_R, hOut_W, hErr_R, hErr_W;

	if( !CreatePipe(&hIn_R , &hIn_W , &sa, 0)
	||  !CreatePipe(&hOut_R, &hOut_W, &sa, 0)
	||  !CreatePipe(&hErr_R, &hErr_W, &sa, 0) )
	{
		m_Error = "CreatePipe failed"; return( false );
	}

	// our ends must not be inherited, otherwise the child never sees EOF on stdin
	SetHandleInformation(hIn_W , HANDLE_FLAG_INHERIT, 0);
	SetHandleInformation(hOut_R, HANDLE_FLAG_INHERIT, 0);
	SetHandleInformation(hErr_R, HANDLE_FLAG_INHERIT, 0);

	std::wstring Cmd;

	for(size_t i=0; i<Args.size(); i++)
	{
		if( i > 0 ) { Cmd += L" "; }

		Cmd += quote_arg(to_wide(Args[i]));
	}

	STARTUPINFOW si; ZeroMemory(&si, sizeof(si)); si.cb = sizeof(si);
	si.dwFlags    = STARTF_USESTDHANDLES;
	si.hStdInput  = hIn_R;
	si.hStdOutput = hOut_W;
	si.hStdError  = hErr_W;

	PROCESS_INFORMATION pi; ZeroMemory(&pi, sizeof(pi));

	// with a full path we start exactly that file, a bare name like "uv" is searched in PATH
	std::wstring App = to_wide(Args[0]);
	bool bFullPath = Args[0].find_first_of("\\/") != std::string::npos;

	BOOL bOkay = CreateProcessW(bFullPath ? App.c_str() : NULL, &Cmd[0], NULL, NULL, TRUE,
		CREATE_NO_WINDOW | CREATE_SUSPENDED,   // no console window; suspended until it is in the job
		NULL, NULL, &si, &pi
	);

	CloseHandle(hIn_R); CloseHandle(hOut_W); CloseHandle(hErr_W);   // child's ends

	if( !bOkay )
	{
		m_Error = "could not start \"" + Args[0] + "\" (CreateProcess error " + std::to_string(GetLastError()) + ")";

		CloseHandle(hIn_W); CloseHandle(hOut_R); CloseHandle(hErr_R);

		return( false );
	}

	// a job object makes sure Kill() also ends the grandchildren (uv -> python)
	m_hJob = CreateJobObjectW(NULL, NULL);

	if( m_hJob )
	{
		JOBOBJECT_EXTENDED_LIMIT_INFORMATION Limit; ZeroMemory(&Limit, sizeof(Limit));
		Limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
		SetInformationJobObject(m_hJob, JobObjectExtendedLimitInformation, &Limit, sizeof(Limit));
		AssignProcessToJobObject(m_hJob, pi.hProcess);
	}

	ResumeThread(pi.hThread);
	CloseHandle(pi.hThread);

	m_hProcess = pi.hProcess; m_hIn = hIn_W; m_hOut = hOut_R; m_hErr = hErr_R;
	m_bRunning = true;

	m_Stderr_Thread = std::thread(&CDL_Process::_Read_Stderr, this);

	return( true );
}

//---------------------------------------------------------
bool CDL_Process::Write(const void *Data, size_t Size)
{
	const char *p = (const char *)Data;

	while( Size > 0 )
	{
		DWORD n = (DWORD)(Size < CHUNK ? Size : CHUNK), done = 0;

		if( !m_hIn || !WriteFile(m_hIn, p, n, &done, NULL) )
		{
			m_Write_Error = "writing to the model process failed (process ended?)"; return( false );
		}

		p += done; Size -= done;
	}

	return( true );
}

//---------------------------------------------------------
bool CDL_Process::Read(void *Data, size_t Size)
{
	char *p = (char *)Data;

	while( Size > 0 )
	{
		DWORD n = (DWORD)(Size < CHUNK ? Size : CHUNK), done = 0;

		if( !ReadFile(m_hOut, p, n, &done, NULL) || done == 0 )
		{
			m_Error = "model process ended unexpectedly"; return( false );
		}

		p += done; Size -= done;
	}

	return( true );
}

//---------------------------------------------------------
// anonymous pipes have no overlapped IO, so peek and nap
bool CDL_Process::Wait_Readable(int Timeout_ms)
{
	ULONGLONG Start = GetTickCount64();

	for(;;)
	{
		DWORD nAvailable = 0;

		if( !PeekNamedPipe(m_hOut, NULL, 0, NULL, &nAvailable, NULL) )
		{
			return( true );   // broken pipe, Read() will report it
		}

		if( nAvailable > 0 )
		{
			return( true );
		}

		if( GetTickCount64() - Start >= (ULONGLONG)Timeout_ms )
		{
			return( false );
		}

		Sleep(20);
	}
}

//---------------------------------------------------------
void CDL_Process::Close_Stdin(void)
{
	if( m_hIn ) { CloseHandle(m_hIn); m_hIn = NULL; }
}

//---------------------------------------------------------
void CDL_Process::Kill(void)
{
	if( m_bRunning && m_hProcess )
	{
		if( m_hJob ) { TerminateJobObject(m_hJob, 1); } else { TerminateProcess(m_hProcess, 1); }
	}
}

//---------------------------------------------------------
int CDL_Process::Wait(void)
{
	if( !m_bRunning ) { return( -1 ); }

	Close_Stdin();

	WaitForSingleObject(m_hProcess, INFINITE);

	DWORD Code = (DWORD)-1; GetExitCodeProcess(m_hProcess, &Code);

	m_bRunning = false;

	if( m_Stderr_Thread.joinable() ) { m_Stderr_Thread.join(); }

	_Close();

	return( (int)Code );
}

//---------------------------------------------------------
void CDL_Process::_Read_Stderr(void)
{
	char Buffer[4096]; DWORD n;

	while( ReadFile(m_hErr, Buffer, sizeof(Buffer), &n, NULL) && n > 0 )
	{
		_Add_Stderr(Buffer, (size_t)n);
	}
}

//---------------------------------------------------------
void CDL_Process::_Close(void)
{
	if( m_hIn      ) { CloseHandle(m_hIn     ); m_hIn      = NULL; }
	if( m_hOut     ) { CloseHandle(m_hOut    ); m_hOut     = NULL; }
	if( m_hErr     ) { CloseHandle(m_hErr    ); m_hErr     = NULL; }
	if( m_hProcess ) { CloseHandle(m_hProcess); m_hProcess = NULL; }
	if( m_hJob     ) { CloseHandle(m_hJob    ); m_hJob     = NULL; }
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

#else // POSIX

//---------------------------------------------------------
bool CDL_Process::Start(const std::vector<std::string> &Args)
{
	if( m_bRunning || Args.empty() ) { m_Error = "process already running or no command"; return( false ); }

	int In[2], Out[2], Err[2], Exec[2];   // Exec: reports a failed execvp to the parent

	if( pipe(In) || pipe(Out) || pipe(Err) || pipe(Exec) )
	{
		m_Error = "pipe() failed"; return( false );
	}

	fcntl(Exec[1], F_SETFD, FD_CLOEXEC);   // closes automatically on successful exec

	std::vector<char *> argv;
	for(size_t i=0; i<Args.size(); i++) { argv.push_back(const_cast<char *>(Args[i].c_str())); }
	argv.push_back(NULL);

	pid_t Pid = fork();

	if( Pid < 0 )
	{
		m_Error = "fork() failed"; return( false );
	}

	if( Pid == 0 )   // child
	{
		setpgid(0, 0);   // own process group, so Kill() also reaches python started by uv

		dup2(In [0], 0); dup2(Out[1], 1); dup2(Err[1], 2);

		close(In[0]); close(In[1]); close(Out[0]); close(Out[1]); close(Err[0]); close(Err[1]); close(Exec[0]);

		execvp(argv[0], argv.data());

		int e = errno; if( write(Exec[1], &e, sizeof(e)) ) {} _exit(127);
	}

	close(In[0]); close(Out[1]); close(Err[1]); close(Exec[1]);

	fcntl(In [1], F_SETFD, FD_CLOEXEC);   // don't leak our ends into later children
	fcntl(Out[0], F_SETFD, FD_CLOEXEC);
	fcntl(Err[0], F_SETFD, FD_CLOEXEC);

	int e = 0;

	if( read(Exec[0], &e, sizeof(e)) == sizeof(e) )   // exec failed
	{
		close(Exec[0]); close(In[1]); close(Out[0]); close(Err[0]);

		waitpid(Pid, NULL, 0);

		m_Error = "could not start \"" + Args[0] + "\": " + strerror(e);

		return( false );
	}

	close(Exec[0]);

	m_Pid = Pid; m_In = In[1]; m_Out = Out[0]; m_Err = Err[0];
	m_bRunning = true;

	m_Stderr_Thread = std::thread(&CDL_Process::_Read_Stderr, this);

	return( true );
}

//---------------------------------------------------------
// writing into a pipe whose reader has died raises SIGPIPE, which would kill the
// whole host application. Block it for this thread and discard a pending one.
bool CDL_Process::Write(const void *Data, size_t Size)
{
	sigset_t Pipe, Old; sigemptyset(&Pipe); sigaddset(&Pipe, SIGPIPE);

	pthread_sigmask(SIG_BLOCK, &Pipe, &Old);

	const char *p = (const char *)Data; bool bOkay = true;

	while( Size > 0 )
	{
		ssize_t n = write(m_In, p, Size < CHUNK ? Size : CHUNK);

		if( n < 0 && errno == EINTR ) { continue; }

		if( n <= 0 )
		{
			m_Write_Error = "writing to the model process failed (process ended?)"; bOkay = false; break;
		}

		p += n; Size -= (size_t)n;
	}

	if( !bOkay )
	{
		struct timespec Zero = { 0, 0 }; sigtimedwait(&Pipe, NULL, &Zero);   // eat pending SIGPIPE
	}

	pthread_sigmask(SIG_SETMASK, &Old, NULL);

	return( bOkay );
}

//---------------------------------------------------------
bool CDL_Process::Read(void *Data, size_t Size)
{
	char *p = (char *)Data;

	while( Size > 0 )
	{
		ssize_t n = read(m_Out, p, Size < CHUNK ? Size : CHUNK);

		if( n < 0 && errno == EINTR ) { continue; }

		if( n <= 0 )
		{
			m_Error = "model process ended unexpectedly"; return( false );
		}

		p += n; Size -= (size_t)n;
	}

	return( true );
}

//---------------------------------------------------------
bool CDL_Process::Wait_Readable(int Timeout_ms)
{
	struct pollfd p; p.fd = m_Out; p.events = POLLIN; p.revents = 0;

	int r = poll(&p, 1, Timeout_ms);

	if( r < 0 )
	{
		return( errno != EINTR );   // real errors: let Read() report them
	}

	return( r > 0 );   // POLLIN, POLLHUP or POLLERR
}

//---------------------------------------------------------
void CDL_Process::Close_Stdin(void)
{
	if( m_In >= 0 ) { close(m_In); m_In = -1; }
}

//---------------------------------------------------------
void CDL_Process::Kill(void)
{
	if( m_bRunning && m_Pid > 0 ) { kill(-m_Pid, SIGTERM); }   // whole process group
}

//---------------------------------------------------------
int CDL_Process::Wait(void)
{
	if( !m_bRunning ) { return( -1 ); }

	Close_Stdin();

	int Status = 0; while( waitpid(m_Pid, &Status, 0) < 0 && errno == EINTR ) {}

	m_bRunning = false;

	if( m_Stderr_Thread.joinable() ) { m_Stderr_Thread.join(); }

	_Close();

	return( WIFEXITED(Status) ? WEXITSTATUS(Status) : -1 );
}

//---------------------------------------------------------
void CDL_Process::_Read_Stderr(void)
{
	char Buffer[4096]; ssize_t n;

	while( (n = read(m_Err, Buffer, sizeof(Buffer))) != 0 )
	{
		if( n < 0 ) { if( errno == EINTR ) continue; break; }

		_Add_Stderr(Buffer, (size_t)n);
	}
}

//---------------------------------------------------------
void CDL_Process::_Close(void)
{
	if( m_In  >= 0 ) { close(m_In ); m_In  = -1; }
	if( m_Out >= 0 ) { close(m_Out); m_Out = -1; }
	if( m_Err >= 0 ) { close(m_Err); m_Err = -1; }
	m_Pid = -1;
}

#endif // POSIX


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
std::string CDL_Process::Get_Stderr(void)
{
	std::lock_guard<std::mutex> Lock(m_Stderr_Lock); return( m_Stderr );
}

//---------------------------------------------------------
// called by the stderr thread: keep everything, and split
// into lines for the caller as long as they are wanted
void CDL_Process::_Add_Stderr(const char *Buffer, size_t n)
{
	std::lock_guard<std::mutex> Lock(m_Stderr_Lock);

	m_Stderr.append(Buffer, n);

	if( !m_bCollect_Lines )
	{
		return;
	}

	for(size_t i=0; i<n; i++)
	{
		if( Buffer[i] == '\n' || Buffer[i] == '\r' )
		{
			if( !m_Line.empty() ) { m_Lines.push_back(m_Line); m_Line.clear(); }
		}
		else if( m_Line.size() < 4096 )
		{
			m_Line += Buffer[i];
		}
	}
}

//---------------------------------------------------------
void CDL_Process::Collect_Lines(bool bCollect)
{
	std::lock_guard<std::mutex> Lock(m_Stderr_Lock);

	m_bCollect_Lines = bCollect;

	if( !bCollect ) { m_Lines.clear(); m_Line.clear(); }
}

//---------------------------------------------------------
bool CDL_Process::Pop_Lines(std::vector<std::string> &Lines)
{
	std::lock_guard<std::mutex> Lock(m_Stderr_Lock);

	Lines.assign(m_Lines.begin(), m_Lines.end()); m_Lines.clear();

	return( !Lines.empty() );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
static bool starts_with(const std::string &s, const char *Prefix)
{
	return( s.compare(0, strlen(Prefix), Prefix) == 0 );
}

static std::string trim(const std::string &s)
{
	size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");

	return( a == std::string::npos ? std::string() : s.substr(a, b - a + 1) );
}

//---------------------------------------------------------
// "Downloading torch (514.2MiB)" / " Downloaded torch"
double CDL_UV_Progress::Parse(const std::string &_Line)
{
	std::string Line = trim(_Line);

	if( starts_with(Line, "Downloading ") )
	{
		size_t Open = Line.rfind(" ("), Close = Line.rfind(')');

		if( Open == std::string::npos || Close == std::string::npos || Close < Open )
		{
			return( -1. );
		}

		std::string Name = Line.substr(12, Open - 12), Size = Line.substr(Open + 2, Close - Open - 2);

		char *Unit = NULL; double Value = strtod(Size.c_str(), &Unit);

		if( Unit == Size.c_str() )
		{
			return( -1. );
		}

		std::string u = trim(Unit);

		if     ( u == "KiB" ) { Value *= 1024.; }
		else if( u == "MiB" ) { Value *= 1024. * 1024.; }
		else if( u == "GiB" ) { Value *= 1024. * 1024. * 1024.; }
		else if( u != "B"   ) { return( -1. ); }

		if( m_Sizes.find(Name) == m_Sizes.end() )
		{
			m_Sizes[Name] = Value; m_Total += Value;
		}
	}
	else if( starts_with(Line, "Downloaded ") )
	{
		std::map<std::string, double>::iterator Size = m_Sizes.find(Line.substr(11));

		if( Size == m_Sizes.end() || Size->second < 0. )
		{
			return( -1. );
		}

		m_Done += Size->second; Size->second = -1.;   // count once
	}
	else
	{
		return( -1. );
	}

	return( m_Total > 0. ? 100. * m_Done / m_Total : -1. );
}

//---------------------------------------------------------
static void put_u64_le(unsigned char *p, uint64_t v)
{
	for(int i=0; i<8; i++) { p[i] = (unsigned char)(v >> (8 * i)); }
}

static uint64_t get_u64_le(const unsigned char *p)
{
	uint64_t v = 0; for(int i=7; i>=0; i--) { v = (v << 8) | p[i]; } return( v );
}

//---------------------------------------------------------
bool CDL_Process::Send_Frame_Header(char Type, uint64_t Size)
{
	unsigned char Head[9]; Head[0] = (unsigned char)Type; put_u64_le(Head + 1, Size);

	return( Write(Head, 9) );
}

//---------------------------------------------------------
bool CDL_Process::Send_Frame(char Type, const void *Data, uint64_t Size)
{
	return( Send_Frame_Header(Type, Size) && (Size == 0 || Write(Data, (size_t)Size)) );
}

//---------------------------------------------------------
bool CDL_Process::Read_Frame_Header(char &Type, uint64_t &Size)
{
	unsigned char Head[9];

	if( !Read(Head, 9) ) { return( false ); }

	Type = (char)Head[0]; Size = get_u64_le(Head + 1);

	return( true );
}

//---------------------------------------------------------
bool CDL_Process::Read_Text(uint64_t Size, std::string &Text)
{
	if( Size > ((uint64_t)1 << 30) ) { m_Error = "text frame too large, protocol out of sync?"; return( false ); }

	Text.assign((size_t)Size, '\0');

	return( Size == 0 || Read(&Text[0], (size_t)Size) );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
bool SDL_Result_Header::Parse(const std::string &Text, std::string &Error)
{
	std::istringstream Lines(Text); std::string Line;

	while( std::getline(Lines, Line) )
	{
		std::string Key, Value; size_t i = Line.find(' ');

		Key   = Line.substr(0, i);
		Value = i == std::string::npos ? "" : Line.substr(i + 1);

		if( Key == "shape" )
		{
			std::istringstream(Value) >> nBands >> nRows >> nCols;
		}
		else if( Key == "dtype" )
		{
			Type = Value;
		}
		else if( Key == "nodata" )
		{
			bNoData = true; NoData = strtod(Value.c_str(), NULL);   // "nan" -> NaN
		}
		else if( Key == "name" )
		{
			Names.push_back(Value);
		}
	}

	if     ( Type == "uint8"   ) { Type_Size = 1; Code = 'b'; }
	else if( Type == "int16"   ) { Type_Size = 2; Code = 's'; }
	else if( Type == "uint16"  ) { Type_Size = 2; Code = 'S'; }
	else if( Type == "int32"   ) { Type_Size = 4; Code = 'i'; }
	else if( Type == "float32" ) { Type_Size = 4; Code = 'f'; }
	else if( Type == "float64" ) { Type_Size = 8; Code = 'd'; }
	else
	{
		Error = "unsupported result data type \"" + Type + "\""; return( false );
	}

	if( nBands < 0 || nRows < 1 || nCols < 1 )   // no bands: vector results only
	{
		Error = "invalid result shape"; return( false );
	}

	return( true );
}

//---------------------------------------------------------
double SDL_Result_Header::Get_Value(const void *Data, size_t i) const
{
	const char *p = (const char *)Data + i * Type_Size;

	switch( Code )
	{
	case 'b': { uint8_t  v; memcpy(&v, p, 1); return( v ); }
	case 's': { int16_t  v; memcpy(&v, p, 2); return( v ); }
	case 'S': { uint16_t v; memcpy(&v, p, 2); return( v ); }
	case 'i': { int32_t  v; memcpy(&v, p, 4); return( v ); }
	case 'f': { float    v; memcpy(&v, p, 4); return( v ); }
	default : { double   v; memcpy(&v, p, 8); return( v ); }
	}
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
std::vector<std::string> DL_Python_Command(bool bUV, const std::string &Executable,
	const std::string &Python_Version, const std::vector<std::string> &Packages, const std::string &Code)
{
	std::vector<std::string> Cmd;

	if( bUV )
	{
		// no --quiet: uv's download lines on stderr are our setup progress
		// --no-project: don't pick up a pyproject.toml from whatever the working directory is
		Cmd = { Executable.empty() ? "uv" : Executable, "run", "--no-project" };

		if( !Python_Version.empty() ) { Cmd.push_back("--python"); Cmd.push_back(Python_Version); }

		for(size_t i=0; i<Packages.size(); i++) { Cmd.push_back("--with"); Cmd.push_back(Packages[i]); }

		Cmd.push_back("python");
	}
	else
	{
		Cmd.push_back(Executable.empty() ? "python" : Executable);
	}

	Cmd.push_back("-c"); Cmd.push_back(Code);

	return( Cmd );
}


///////////////////////////////////////////////////////////
//                                                       //
///////////////////////////////////////////////////////////

//---------------------------------------------------------
static std::string tail(const std::string &s, size_t n = 4000)
{
	return( s.size() <= n ? s : "..." + s.substr(s.size() - n) );
}

//---------------------------------------------------------
// 'D' frame(s) of the input, rows taken from the bands and written
// in chunks of about 1 MB
static bool DL_Send_Input(CDL_Process &Process, const SDL_Input &Input)
{
	const uint64_t nCells = (uint64_t)Input.nRows * Input.nCols;

	uint64_t Total = 0;

	for(size_t b=0; b<Input.Bands.size(); b++)
	{
		Total += nCells * Input.Bands[b].Type_Size;
	}

	std::vector<char> Buffer;

	for(size_t b=0; b<Input.Bands.size(); b++)
	{
		const SDL_Input_Band &Band = Input.Bands[b];

		if( !Input.bOne_Frame || b == 0 )
		{
			if( !Process.Send_Frame_Header('D', Input.bOne_Frame ? Total : nCells * Band.Type_Size) )
			{
				return( false );
			}
		}

		size_t Row_Size = (size_t)Input.nCols * Band.Type_Size;

		if( Row_Size == 0 ) { continue; }

		int nChunk = (int)(std::max)((size_t)1, ((size_t)1 << 20) / Row_Size);

		Buffer.resize((size_t)nChunk * Row_Size);

		for(int y=0; y<Input.nRows; y+=nChunk)
		{
			int n = (std::min)(nChunk, Input.nRows - y);

			for(int i=0; i<n; i++)
			{
				Band.Get_Row(y + i, Buffer.data() + (size_t)i * Row_Size);
			}

			if( !Process.Write(Buffer.data(), (size_t)n * Row_Size) )
			{
				return( false );
			}
		}
	}

	return( true );
}

//---------------------------------------------------------
bool DL_Run_Model(
	const std::vector<std::string>             &Cmd,
	const std::string                          &Request_JSON,
	const SDL_Input                            &Input,
	SDL_Result_Header                          &Header,
	std::vector<char>                          &Result,
	const SDL_Callbacks                        &Callbacks,
	std::string                                &Error)
{
	CDL_Process Process;

	Process.Collect_Lines(true);   // stderr lines before the first frame are uv's setup output

	if( !Process.Start(Cmd) )
	{
		Error = Process.Get_Error(); return( false );
	}

	//-----------------------------------------------------
	// The input is written from its own thread: while uv installs the environment
	// nobody reads stdin, the pipe is full after a few KB and the writer blocks for
	// minutes. Meanwhile this thread shows uv's progress and can still cancel.
	// A failed write is not the end: the model may still send an 'E' frame telling why.
	std::atomic<bool> bWriting(true);

	std::thread Writer([&Process, &Request_JSON, &Input, &bWriting]()
	{
		if( Process.Send_Frame('H', Request_JSON.data(), Request_JSON.size()) )
		{
			DL_Send_Input(Process, Input);
		}

		Process.Close_Stdin();   // Python sees EOF after the data

		bWriting = false;
	});

	//-----------------------------------------------------
	bool bResult = false, bCancelled = false, bStop = false, bSetup = true; std::string Model_Error;

	CDL_UV_Progress UV_Progress;

	while( !bStop && !bResult )
	{
		// wait for the next frame, meanwhile pass on uv's output and give a chance to cancel
		while( !Process.Wait_Readable(200) )
		{
			std::vector<std::string> Lines;

			if( bSetup && Process.Pop_Lines(Lines) && Callbacks.Setup )
			{
				for(size_t i=0; i<Lines.size(); i++)
				{
					Callbacks.Setup(Lines[i], UV_Progress.Parse(Lines[i]));
				}
			}

			if( Callbacks.Idle && !Callbacks.Idle() )
			{
				bCancelled = true; bStop = true; break;
			}
		}

		if( bStop ) { break; }

		char Type; uint64_t Size; std::string Text;

		if( !Process.Read_Frame_Header(Type, Size) ) { break; }

		if( bSetup )   // first frame: Python runs, uv is done. Flush, then stop collecting.
		{
			std::vector<std::string> Lines;

			if( Process.Pop_Lines(Lines) && Callbacks.Setup )
			{
				for(size_t i=0; i<Lines.size(); i++)
				{
					Callbacks.Setup(Lines[i], UV_Progress.Parse(Lines[i]));
				}
			}

			Process.Collect_Lines(false); bSetup = false;
		}

		switch( Type )
		{
		case 'L':
			if( !Process.Read_Text(Size, Text) ) { bStop = true; break; }
			if( Callbacks.Log ) { Callbacks.Log(Text); }
			break;

		case 'P':
			if( !Process.Read_Text(Size, Text) ) { bStop = true; break; }
			if( Callbacks.Progress && !Callbacks.Progress(strtod(Text.c_str(), NULL)) )
			{
				bCancelled = true; bStop = true;
			}
			break;

		case 'E':
			Process.Read_Text(Size, Model_Error); bStop = true;
			break;

		case 'V': {
			std::vector<char> Bytes((size_t)Size);

			if( !Process.Read(Bytes.data(), (size_t)Size) ) { bStop = true; break; }

			if( Callbacks.Shapes ) { Callbacks.Shapes(Bytes); }
			break; }

		case 'H':
			if( !Process.Read_Text(Size, Text) || !Header.Parse(Text, Error) ) { bStop = true; }
			break;

		case 'D':
			if( Header.Type_Size == 0 )
			{
				Error = "result data arrived before its header"; bStop = true; break;
			}

			if( Size != (uint64_t)Header.nBands * Header.nRows * Header.nCols * Header.Type_Size )
			{
				Error = "result data size does not match its header"; bStop = true; break;
			}

			Result.resize((size_t)Size);

			bResult = Process.Read(Result.data(), (size_t)Size); bStop = !bResult;
			break;

		default:
			Error = std::string("unknown frame type '") + Type + "', is something writing to stdout?";
			bStop = true;
			break;
		}
	}

	// Without a result the process is cancelled, failed or out of sync: end it, which also
	// releases a writer still blocked on a full pipe. With a result it ends by itself.
	if( !bResult || bWriting )
	{
		Process.Kill();
	}

	Writer.join();

	int Exit_Code = Process.Wait();

	//-----------------------------------------------------
	if( bResult )
	{
		return( true );
	}

	if( bCancelled )
	{
		Error = "cancelled by user";
	}
	else if( !Model_Error.empty() )
	{
		Error = "model failed:\n" + Model_Error;
	}
	else
	{
		if( Error.empty() ) { Error = Process.Get_Error(); }
		if( Error.empty() ) { Error = Process.Get_Write_Error(); }

		Error += "\nexit code " + std::to_string(Exit_Code) + ", stderr:\n" + tail(Process.Get_Stderr());
	}

	return( false );
}
