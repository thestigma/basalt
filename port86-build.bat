@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d G:\Hermes_workspace\temp\basalt-rebase-clone
cmake --build build-port86 --target basalt -j 12
echo BUILD_RC=%ERRORLEVEL%
