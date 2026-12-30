@echo off
setlocal
cd /d "%~dp0..\.."
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vcvars=%%i\VC\Auxiliary\Build\vcvars64.bat"
call "%vcvars%" >nul || exit /b 1
if not exist build mkdir build
set "AMP=..\Basalt-Ampere"
set "CUDA13=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
cl /nologo /c /EHsc /std:c++20 /O2 /DNDEBUG /MT /Zc:__cplusplus /utf-8 /DBASALT_CUDA_CC=86 /DBASALT_NVTX=1 /D_CRT_SECURE_NO_WARNINGS /I%AMP%\src /I%AMP%\include tools\muse\muse_encoder.cpp /Fo:build\muse_encoder.obj || exit /b 1
cl /nologo /EHsc /std:c++17 /O2 /arch:AVX2 /W3 /D_CRT_SECURE_NO_WARNINGS /wd4244 /MT /bigobj /DSNEO_MANAGED_MUSE master.cpp build\muse_encoder.obj /Fo:build\managed.obj /Fe:build\sneo-managed.exe /link /LIBPATH:%AMP%\build /LIBPATH:%AMP%\build\tools\vision /LIBPATH:"%CUDA13%\lib\x64" model_museglimmer.lib museglimmer_vision.lib museglimmer_vision_prep.lib vision_core.lib prefill_mxfp8.lib kernels.lib kernels_tile.lib cublas_library.lib core.lib model_file.lib platform.lib cudart_static.lib cudadevrt.lib dxgi.lib advapi32.lib user32.lib shell32.lib ole32.lib uuid.lib ws2_32.lib || exit /b 1
