@echo off
setlocal
set "ROOT=%~dp0"

rem Optional local override (git-ignored) or pre-set VCVARS environment variable
if not defined VCVARS (
    if exist "%ROOT%build.local.bat" call "%ROOT%build.local.bat"
)
if defined VCVARS (
    if exist "%VCVARS%" goto :vc_ready
)

rem Auto-detect Visual Studio / Build Tools via vswhere (avoid parentheses in IF blocks)
set "PF86=%ProgramFiles(x86)%"
set "VSWHERE=%PF86%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2^>nul`) do (
        if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
    )
)
if defined VCVARS (
    if exist "%VCVARS%" goto :vc_ready
)

if exist "%PF86%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%PF86%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if exist "%PF86%\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%PF86%\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
if exist "%ProgramFiles%\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"

if not defined VCVARS goto :vc_missing
if exist "%VCVARS%" goto :vc_ready

:vc_missing
echo [ERROR] vcvars64.bat not found. Please install Visual Studio C++ Build Tools or set VCVARS manually.
exit /b 1

:vc_ready
call "%VCVARS%" >nul
if errorlevel 1 (
    echo [ERROR] Failed to initialize MSVC x64 environment
    exit /b 1
)

if not exist "%ROOT%build" mkdir "%ROOT%build"
if not exist "%ROOT%dist"  mkdir "%ROOT%dist"

echo [1/3] Compiling C++ objects (x64, /O2 /arch:AVX2 /GL /MT /utf-8)...
cl /nologo /c /utf-8 /std:c++17 /O2 /Oi /Ot /GL /arch:AVX2 /EHsc /MT /W3 /DWIN32 /DNDEBUG ^
   /Fo"%ROOT%build\\" ^
   "%ROOT%src\twitch_main.cpp" "%ROOT%src\twitch_gpu.cpp"
if errorlevel 1 exit /b 1

echo [2/3] Generating PiPL (eSVR=13.25) and compiling resource...
py "%ROOT%src\gen_pipl.py" 25 "%ROOT%src\twitch_pipl.bin"
if errorlevel 1 exit /b 1
rc /nologo /fo "%ROOT%build\twitch_pipl.res" "%ROOT%src\twitch_pipl.rc"
if errorlevel 1 exit /b 1

echo [3/3] Linking unified Twitch.aex (AE 2020~2027, MFR+GPU)...
link /nologo /DLL /LTCG /OPT:REF /OPT:ICF ^
     /OUT:"%ROOT%dist\Twitch.aex" ^
     /IMPLIB:"%ROOT%build\Twitch.lib" /PDB:"%ROOT%build\Twitch.pdb" ^
     "%ROOT%build\twitch_main.obj" "%ROOT%build\twitch_gpu.obj" "%ROOT%build\twitch_pipl.res" ^
     kernel32.lib
if errorlevel 1 exit /b 1

echo [DONE] Built: %ROOT%dist\Twitch.aex
endlocal
