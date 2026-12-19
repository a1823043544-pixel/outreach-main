@echo off
setlocal
pushd "%~dp0project" || (echo Extract the entire ZIP first. & pause & exit /b 1)
echo Outreach - Preparing the local dashboard...
set "PYTHONHOME="
set "PYTHONPATH="
set "VIRTUAL_ENV="
set "UV_EXE=.runtime\uv.exe"
if exist "%UV_EXE%" goto launch
where uv.exe >nul 2>&1
if not errorlevel 1 (
    set "UV_EXE=uv.exe"
    goto launch
)
py -3.10 -V >nul 2>&1
if not errorlevel 1 (
    py -3.10 launcher.py
    goto finish
)
echo First run - downloading a private runtime. Your installed Python will not change.
if not exist .runtime mkdir .runtime
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $zip='.runtime\uv.zip'; Invoke-WebRequest -UseBasicParsing 'https://github.com/astral-sh/uv/releases/download/0.13.15/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip; if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne 'acd56d3aa1f34368c52f7f5d3230abdf3e17f43247c396c0096821f5219b5c6c') { throw 'Failed installer verification' }; Expand-Archive -LiteralPath $zip -DestinationPath .runtime -Force"
if errorlevel 1 goto failed
:launch
"%UV_EXE%" run --no-project --python 3.10 --with-requirements requirements.txt python launcher.py
:finish
if errorlevel 1 goto failed
popd
exit /b 0
:failed
echo Startup failed. Check internet access or install uv and retry. Results.html works offline.
popd
pause
exit /b 1
