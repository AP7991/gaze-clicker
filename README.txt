GAZE CLICKER for Windows
Look to point. Double-blink to click. Works everywhere on your computer.

SET UP (once)
  1. Unzip this folder somewhere permanent, e.g. Documents\Gaze Clicker.
  2. Double-click install.bat. (If Windows shows "Windows protected your PC", click More info > Run anyway.)
     - If Node.js isn't installed it installs it first; then run install.bat a second time.
  3. It adds a "Gaze Clicker" shortcut to your desktop and Start menu, and starts the app.
  If Windows asks about camera access, allow it (Settings > Privacy & security > Camera >
  "Let desktop apps access your camera" must be on).

FIRST RUN: CALIBRATION (about 1.5 minutes)
  The screen turns white. Don't touch the mouse until it's finished.
  Step 1  Head still, follow the red dot with your eyes into every corner.
  Step 2  Eyes locked on the pulsing dot while you slowly move your head.
  Step 3  Double-blink when the dot turns black (5 times) so it learns your blink.
  Step 4  Look at five dots to measure accuracy.
  Your calibration is saved, so next time it starts tracking straight away.

USING IT
  Double-blink       Zoom-to-click: a magnified view of where you're looking opens.
                     Look at the exact spot and double-blink again to click it.
                     Look away or press Esc to cancel.
                     (Turn zoom off with Ctrl+Alt+Z to click straight away.)
  Snap to buttons    If a click lands just beside a button or link, it clicks the button.
  Learning           Every normal mouse click you make teaches it a little more
                     (you look where you click), so it keeps getting more accurate.

HOTKEYS (work in any app)
  Ctrl+Alt+P             Pause / resume (pausing turns the camera off)
  Ctrl+Alt+C             Recalibrate
  Ctrl+Alt+Arrow keys    Nudge the dot onto exactly where you're looking. Hold to keep moving;
                         it's remembered for that part of the screen.
  Ctrl+Alt+Z             Zoom-to-click on/off
  Ctrl+Alt+M             Switch between "red dot" and "mouse cursor follows my eyes"
  Ctrl+Alt+V             Show / hide the camera preview
  Esc                    Cancel an open zoom

TRAY ICON (red dot near the clock)
  Pause, recalibrate, modes, zoom, snap, learning, camera preview, Start with Windows, Quit.

TIPS FOR ACCURACY
  - Light your face evenly from the front; avoid a bright window behind you.
  - A camera centred BELOW the screen sees your eyes much better when you look down.
  - A 1080p or better webcam helps a lot.
  - Sit where you calibrated. If you move a lot, press Ctrl+Alt+C.

UPDATES (automatic)
  Gaze Clicker checks GitHub for a new version when it starts and every few hours.
  It downloads only the changed code and restarts itself in a few seconds.
  Tray menu > "Check for updates" checks right away.
  Your calibration and settings are never touched by updates.

SAVING
  Calibration saves automatically: after calibrating, after every nudge, while it learns
  from your clicks, every 2 minutes, and when you quit. The previous copy is kept as a backup.

NOTES
  - Works on your main monitor.
  - Everything runs on your computer. No video is saved or sent anywhere.
  - Settings and calibration are stored in %APPDATA%\gaze-clicker.
  - To uninstall: Quit from the tray, delete this folder and the shortcuts.
