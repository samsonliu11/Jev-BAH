@echo off
rem installer for windows: creates .venv with the pinned requirements
rem usage: install.bat [realdata or live]
setlocal
cd /d "%~dp0"
set "PY="
for %%V in (3.12 3.11 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V"
  )
)
if not defined PY (where python >nul 2>nul && set "PY=python")
if not defined PY goto nopython
%PY% -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)"
if errorlevel 1 goto badpython
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)"
  if errorlevel 1 goto badvenv
) else (
  %PY% -m venv .venv
  if errorlevel 1 goto fail
)
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 echo Warning: pip could not be upgraded; continuing with the installed pip.
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
if /i "%~1"=="realdata" (
  .venv\Scripts\python.exe -m pip install -r requirements\realdata.txt
  if errorlevel 1 goto fail
)
if /i "%~1"=="live" (
  .venv\Scripts\python.exe -m pip install -r requirements\live.txt
  if errorlevel 1 goto fail
)
.venv\Scripts\python.exe -c "import numpy, scipy, sklearn, matplotlib"
if errorlevel 1 goto fail
.venv\Scripts\python.exe run.py --check-environment --no-torch-probe
if errorlevel 1 echo Note: the environment check reported problems (see above).
echo.
echo Installed. Start with:  launch.bat            (GUI)
echo                         launch.bat --cli      (text menu)
echo                         launch.bat --offline  (offline reproduction)
exit /b 0

:nopython
echo Python 3.10, 3.11 or 3.12 not found. Install Python 3.12 from https://www.python.org/downloads/ and run install.bat again.
exit /b 1

:badpython
echo Python 3.10, 3.11 or 3.12 is required.
exit /b 1

:badvenv
echo The existing .venv uses an unsupported Python version. Delete the .venv folder and run install.bat again.
exit /b 1

:fail
echo Installation failed: see the messages above, then run install.bat again.
exit /b 1
