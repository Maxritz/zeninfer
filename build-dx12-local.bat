@echo off
setlocal
rem Local build for this laptop: Intel Xe iGPU + DX Agility/DirectStorage/dxc from
rem ..\dxstuff. Nothing here touches a remote path or the git remote.
rem Append, never prepend: Strawberry's DLLs must not shadow SDK tools.
set "PATH=%PATH%;C:\Strawberry\c\bin"
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" 10.0.28000.0
if errorlevel 1 exit /b 1
cd /d %~dp0
cmake -S . -B build-dx12-new -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DZEN_BUILD_D3D12=ON -DZEN_BUILD_TESTS=ON ^
  -DZEN_DXC_DIR=%~dp0..\dxstuff\dxc-rel\bin\x64 ^
  -DZEN_D3D12_AGILITY_DIR=%~dp0..\dxstuff\agility ^
  -DZEN_DSTORAGE_DIR=%~dp0..\dxstuff\directstorage ^
  -DZEN_MOE_CACHE_MODEL=C:\models\Tiny-Moe.Q4_K_M.gguf ^
  -DZEN_KV_QUANT_MODEL=C:\models\Qwen3-30B-A3B-abliterated-erotic.i1-Q2_K.gguf
if errorlevel 1 exit /b 1
cmake --build build-dx12-new
exit /b %errorlevel%
