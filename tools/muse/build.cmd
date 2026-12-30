@echo off
setlocal
cd /d "%~dp0..\.."
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vcvars=%%i\VC\Auxiliary\Build\vcvars64.bat"
call "%vcvars%" >nul || exit /b 1
if not exist build mkdir build
if not defined CUDA_PATH (echo Set CUDA_PATH to your CUDA Toolkit installation. & exit /b 1)
"%CUDA_PATH%\bin\nvcc.exe" -arch=sm_86 -std=c++17 -O3 -Xcompiler /MT -c tools\muse\vision\kernels.cu -o build\muse_kernels.obj || exit /b 1
cl /nologo /c /EHsc /std:c++20 /O2 /DNDEBUG /MT /Zc:__cplusplus /utf-8 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /I"%CUDA_PATH%\include" tools\muse\vision\preprocess.cpp tools\muse\vision\decode.cpp tools\muse\vision\encoder.cpp tools\muse\muse_encoder.cpp /Fo:build\ || exit /b 1
cl /nologo /EHsc /std:c++17 /O2 /arch:AVX2 /W3 /D_CRT_SECURE_NO_WARNINGS /wd4244 /MT /bigobj /DSNEO_MANAGED_MUSE master.cpp build\muse_encoder.obj build\encoder.obj build\decode.obj build\preprocess.obj build\muse_kernels.obj /Fo:build\managed.obj /Fe:build\sneo-managed.exe /link /LIBPATH:"%CUDA_PATH%\lib\x64" cudart_static.lib cublas.lib windowscodecs.lib advapi32.lib user32.lib shell32.lib ole32.lib uuid.lib ws2_32.lib || exit /b 1
