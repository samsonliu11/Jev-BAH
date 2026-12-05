@echo off
rem launcher for windows; arguments go to run.py
setlocal
cd /d "%~dp0"
set "PY="
if exist .venv\Scripts\python.exe set "PY=.venv\Scripts\python.exe"
if not defined PY (
  for %%V in (3.12 3.11 3.10) do (
    if not defined PY (
      py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V"
    )
  )
)
if not defined PY (where python >nul 2>nul && set "PY=python")
if not defined PY goto nopython
%PY% -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul
if errorlevel 1 goto badpython
%PY% -c "import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in ('numpy','scipy','sklearn','yaml','filelock')) else 1)" >nul 2>nul
if errorlevel 1 echo Required packages are missing for %PY%. Run install.bat; until then only checks such as launch.bat --check-environment work and experiments are blocked.
%PY% run.py %*
exit /b %errorlevel%

:nopython
echo Python 3.10, 3.11 or 3.12 was not found; run install.bat first.
exit /b 1

:badpython
echo The selected Python is not 3.10, 3.11 or 3.12. Delete the .venv folder and run install.bat again.
exit /b 1
