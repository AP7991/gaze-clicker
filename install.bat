@echo off
setlocal
title Gaze Clicker setup
cd /d "%~dp0"
echo.
echo  ==== Gaze Clicker setup ====
echo.

rem --- running from inside the zip? (Windows puts it in a Temp folder) ---
echo "%~dp0" | findstr /i "\\Temp\\ \\AppData\\Local\\Temp" >nul
if not errorlevel 1 (
  echo  It looks like this is running from INSIDE the zip file.
  echo  Close this window, right-click the zip and choose "Extract All...",
  echo  then open the extracted folder and double-click install.bat there.
  echo.
  pause
  exit /b 1
)
if not exist "%~dp0main.js" (
  echo  Some files are missing. Extract the whole zip first ^(right-click it ^> Extract All^).
  pause
  exit /b 1
)

where node >nul 2>nul
if errorlevel 1 (
  echo  Node.js is needed once to set up the app. Installing it now...
  winget install -e --id OpenJS.NodeJS.LTS --accept-source-agreements --accept-package-agreements
  echo.
  echo  Node.js is installed. Close this window and double-click install.bat again.
  pause
  exit /b
)

echo  [1/3] Downloading the app's parts (about 150 MB, one time - this can take a few minutes)...
call npm install --no-fund --no-audit

if not exist "node_modules\electron\dist\electron.exe" (
  echo.
  echo  Retrying the main download...
  if exist "node_modules\electron\install.js" call node "node_modules\electron\install.js"
)
if not exist "node_modules\electron\dist\electron.exe" (
  echo.
  echo  Retrying with a fresh download...
  if exist "node_modules\electron" rmdir /s /q "node_modules\electron"
  call npm install electron --no-fund --no-audit --save-dev
)
if not exist "node_modules\electron\dist\electron.exe" (
  echo.
  echo  ============================================================
  echo   The download didn't finish. Please check:
  echo    - you're connected to the internet
  echo    - antivirus / firewall isn't blocking Node.js
  echo   Then run install.bat again. Take a photo of any red error
  echo   text above if it keeps happening.
  echo  ============================================================
  pause
  exit /b 1
)

echo  [2/3] Downloading the eye-tracking model...
if not exist "app\models" mkdir "app\models"
if not exist "app\models\face_landmarker.task" (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing -Uri 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -OutFile 'app\models\face_landmarker.task'"
)

if not exist "app\models\hand_landmarker.task" (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing -Uri 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile 'app\models\hand_landmarker.task'"
)

echo  [3/3] Adding a "Gaze Clicker" shortcut to your desktop and Start menu...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0make-shortcut.ps1" -AppDir "%~dp0."

echo.
echo  Done! Starting Gaze Clicker...
start "" wscript.exe "%~dp0Start Gaze Clicker.vbs"
timeout /t 3 >nul
