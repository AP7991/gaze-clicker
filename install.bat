@echo off
setlocal
title Gaze Clicker setup
cd /d "%~dp0"
echo.
echo  ==== Gaze Clicker setup ====
echo.

where node >nul 2>nul
if errorlevel 1 (
  echo  Node.js is needed once to set up the app. Installing it now...
  winget install -e --id OpenJS.NodeJS.LTS --accept-source-agreements --accept-package-agreements
  echo.
  echo  Node.js is installed. Close this window and double-click install.bat again.
  pause
  exit /b
)

echo  [1/3] Downloading the app's parts (about 150 MB, one time)...
call npm install --no-fund --no-audit
if errorlevel 1 (
  echo.
  echo  Download failed. Check your internet connection and run install.bat again.
  pause
  exit /b 1
)

echo  [2/3] Downloading the eye-tracking model...
if not exist "app\models" mkdir "app\models"
if not exist "app\models\face_landmarker.task" (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing -Uri 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -OutFile 'app\models\face_landmarker.task'"
)

echo  [3/3] Adding a "Gaze Clicker" shortcut to your desktop and Start menu...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0make-shortcut.ps1" -AppDir "%~dp0."

echo.
echo  Done! Starting Gaze Clicker...
start "" wscript.exe "%~dp0Start Gaze Clicker.vbs"
timeout /t 3 >nul
