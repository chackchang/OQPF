@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo  Building OQPF_Server (Windows 7 / Python 3.8 / PyInstaller)
echo ============================================================

pyinstaller --noconfirm --onedir --console --name OQPF_Server ^
  --paths .. --paths ..\utils ^
  --collect-all timm ^
  --collect-all safetensors ^
  --collect-all onnxruntime ^
  --hidden-import cv2 ^
  --hidden-import waitress ^
  --hidden-import point_rgb_transpose ^
  --hidden-import flask ^
  --hidden-import dataset.native_roi ^
  --collect-submodules oqpf ^
  --collect-submodules dataset ^
  deploy_server.py

if errorlevel 1 goto :error

set "DIST=dist\OQPF_Server"
if not exist "%DIST%" goto :error

rem Remove PyInstaller-collected VC++ runtime DLLs.  On Win7 these bundled
rem copies take precedence over System32 and can break c10.dll with
rem [WinError 127]; use the system VC++ 2019 (vs/16) runtime instead.
for %%F in (VCRUNTIME140.dll vcruntime140_1.dll msvcp140.dll msvcp140_1.dll concrt140.dll) do (
  if exist "%DIST%\%%F" (
    del /f /q "%DIST%\%%F"
    echo [clean] removed %%F
  )
)

copy /Y "deploy_config.example.json" "%DIST%\deploy_config.json" >nul
copy /Y "..\configs\classes.yaml" "%DIST%\classes.yaml" >nul
if not exist "%DIST%\checkpoints" mkdir "%DIST%\checkpoints"

> "%DIST%\启动推理接口服务.bat" echo @echo off
>>"%DIST%\启动推理接口服务.bat" echo cd /d "%%~dp0"
>>"%DIST%\启动推理接口服务.bat" echo OQPF_Server.exe
>>"%DIST%\启动推理接口服务.bat" echo if errorlevel 1 pause
copy /Y "%DIST%\启动推理接口服务.bat" "%DIST%\start_server.bat" >nul

echo.
echo Build complete: %CD%\%DIST%
echo.
echo Next steps:
echo   1. Copy the OQ-PF checkpoint, DINO/Point-MAE weights and
echo      yolo_bead_seg.onnx into "%DIST%\checkpoints"
echo   2. Edit "%DIST%\deploy_config.json"
echo   3. Target Win7: install VC++ 2019 (vs/16) x64 runtime + KB2533623 + KB2999226
echo   4. Double-click "%DIST%\启动推理接口服务.bat"
echo.
pause
exit /b 0

:error
echo.
echo Build failed. Check the PyInstaller output above.
pause
exit /b 1
