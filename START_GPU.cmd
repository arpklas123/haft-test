@echo off
setlocal
set "HAFT_PROJECT=%~dp0"
if exist "%HAFT_PROJECT%bootstrap_gpu.py" goto projectfound
set "HAFT_PROJECT=%USERPROFILE%\Downloads\haft-gpu-v1\haft-gpu-v1\"
if exist "%HAFT_PROJECT%bootstrap_gpu.py" goto projectfound
set "HAFT_PROJECT=%USERPROFILE%\Downloads\haft-gpu-v1\"
if exist "%HAFT_PROJECT%bootstrap_gpu.py" goto projectfound
echo Could not find bootstrap_gpu.py. Put this launcher next to that file.
pause
exit /b 1

:projectfound
cd /d "%HAFT_PROJECT%"
where py >nul 2>nul
if errorlevel 1 goto directpaths
for %%V in (3.13 3.12 3.11) do (
  py -%%V -c "import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,13)))" >nul 2>nul
  if not errorlevel 1 (
    set "HAFT_VERSION=%%V"
    goto launchpy
  )
)

:directpaths
for %%V in (313 312 311) do (
  call :probe "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
  if defined HAFT_PYTHON goto launchdirect
  call :probe "%ProgramFiles%\Python%%V\python.exe"
  if defined HAFT_PYTHON goto launchdirect
)
echo.
echo No supported Python 3.11-3.13 was found.
echo Installed launcher versions:
py -0p 2>nul
echo.
echo Install Python 3.13 64-bit alongside your existing Python, then run this file again.
echo The newest/default Python is intentionally not selected.
pause
exit /b 1

:launchpy
echo Selected Python %HAFT_VERSION%
if /I "%~1"=="--check-python" (
  py -%HAFT_VERSION% -c "import sys; print(sys.version); print(sys.executable)"
  exit /b
)
py -%HAFT_VERSION% "%HAFT_PROJECT%bootstrap_gpu.py"
goto finished

:launchdirect
echo Selected %HAFT_PYTHON%
if /I "%~1"=="--check-python" (
  "%HAFT_PYTHON%" -c "import sys; print(sys.version); print(sys.executable)"
  exit /b
)
"%HAFT_PYTHON%" "%HAFT_PROJECT%bootstrap_gpu.py"
goto finished

:finished
if errorlevel 1 (
  echo.
  echo Startup failed. See bootstrap_error.txt or runs\dashboard.log.
  pause
  exit /b 1
)
exit /b 0

:probe
if not exist "%~1" exit /b 0
"%~1" -c "import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,13)))" >nul 2>nul
if not errorlevel 1 set "HAFT_PYTHON=%~1"
exit /b 0
