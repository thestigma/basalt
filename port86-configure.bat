@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d G:\Hermes_workspace\temp\basalt-rebase-clone
cmake -S . -B build-port86 -G Ninja -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
echo CONFIGURE_RC=%ERRORLEVEL%
