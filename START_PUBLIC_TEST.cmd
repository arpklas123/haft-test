@echo off
setlocal
set "HAFT_PUBLIC_SCRIPT=%~dp0public_test_runner.py"
set "HAFT_PROJECT=%~dp0"
if exist "%HAFT_PROJECT%bootstrap_gpu.py" goto projectfound
set "HAFT_PROJECT=%USERPROFILE%\Downloads\haft-gpu-v1\haft-gpu-v1\"
if exist "%HAFT_PROJECT%bootstrap_gpu.py" goto projectfound
set "HAFT_PROJECT=%USERPROFILE%\Downloads\haft-gpu-v1\"
if exist "%HAFT_PROJECT%bootstrap_gpu.py" goto projectfound
echo Could not find the HAFT project. Put these two files next to bootstrap_gpu.py.
pause
exit /b 1
:projectfound
if not exist "%HAFT_PUBLIC_SCRIPT%" (
  echo Extract both files from public-test-v1.zip before running this launcher.
  pause
  exit /b 1
)
if not exist "%HAFT_PROJECT%.gpu-venv\Scripts\python.exe" (
  echo The validated GPU Python environment was not found.
  pause
  exit /b 1
)
cd /d "%HAFT_PROJECT%"
"%HAFT_PROJECT%.gpu-venv\Scripts\python.exe" -u "%HAFT_PUBLIC_SCRIPT%" --project "%HAFT_PROJECT%."
if errorlevel 1 (
  echo Public test stopped. Read the error above; existing results are preserved.
  pause
  exit /b 1
)
echo Public test finished. Results: runs\gpu-public-v1
pause
