GAZE CLICKER for Windows
Look to point. Raise one finger to click. Works everywhere on your computer.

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
  Step 3  Raise one finger where the camera can see it (checks finger clicking works).
  Step 4  Look at five dots to measure accuracy.
  Your calibration is saved, so next time it starts tracking straight away.

AIR MOUSE (the default pointer - most accurate, no calibration)
  Hold your hand up in front of the webcam, palm towards the screen:
    Move        open hand - the cursor follows the centre of your palm
    Click       pinch thumb + index together; keep pinching and move to drag
    Right-click pinch thumb + middle finger
    Scroll      two fingers up (index + middle), move your hand up or down
    Stop        make a fist - the cursor freezes so you can move your hand back (like lifting a mouse)
  Small, slow hand movements move the cursor a pixel at a time; fast movements cross the screen.
  Control panel: Speed and Steadiness sliders. Clicking on/off: Ctrl+Alt+K.
  Switch to eye tracking (or back) at the top of the control panel or in the tray menu.

CONTROL PANEL
  Opens when Gaze Clicker starts. Reopen it any time: click the red dot icon by the clock,
  double-click the desktop shortcut again, or press Ctrl+Alt+G. Closing it keeps the app running.
  Recalibrate just the part you need:
    Quick re-centre (5 s)   after moving the camera, the laptop screen or your seat
    Eyes / Head movement / Finger click test / Accuracy check / Full calibration

USING IT
  Raise one finger   Zoom-to-click: a magnified view of where you're looking opens.
                     Look at the exact spot and raise one finger again to click it.
                     Look away or press Esc to cancel.
                     (Turn zoom off with Ctrl+Alt+Z to click straight away.)
  Snap to buttons    If a click lands just beside a button or link, it clicks the button.
  Learning           Every normal mouse click you make teaches it a little more
                     (you look where you click), so it keeps getting more accurate.

HOTKEYS (work in any app)
  Ctrl+Alt+P             Pause / resume (pausing turns the camera off)
  Ctrl+Alt+T             Train (click targets, endless) / stop training
  Ctrl+Alt+R             Quick re-centre (5 seconds) - after moving the camera or your seat
  Ctrl+Alt+C             Full calibration
  Ctrl+Alt+G             Open the control panel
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
  - Moving your head closer/further/sideways is handled automatically.
  - If the camera or laptop screen moves, press Ctrl+Alt+R (5-second re-centre).

UPDATES (automatic)
  Gaze Clicker checks GitHub for a new version when it starts and every few hours.
  It downloads only the changed code and restarts itself in a few seconds.
  Tray menu > "Check for updates" checks right away.
  Your calibration and settings are never touched by updates.

SAVING
  Calibration saves automatically: after calibrating, after every nudge, while it learns
  from your clicks, every 2 minutes, and when you quit. The previous copy is kept as a backup.

TRAINING (makes it more accurate the more you do)
  Control panel > "Train it" or Ctrl+Alt+T. Targets appear all over the screen: look at the centre
  of each one, then click it with the mouse. Every click is a perfectly labelled example.
  - It scores each target BEFORE learning from it, so the accuracy shown is honest.
  - It retrains in the background every 15 targets and puts more targets where you're least accurate.
  - Every 45 targets it asks you to sit back, lean in or move a little, so it learns to cope with that.
  - After about 100 targets a personal neural network joins in and keeps improving with more data.
  - It never stops by itself: press Esc or "Stop training" when you want. Everything is saved
    straight into Gaze Clicker (every 20 targets and when you stop). Next time it carries on from
    where you left off: total targets, accuracy history and weak spots are kept.
  - The training screen is split into 100 blocks, coloured green (accurate) to red (needs work).
    Click or drag across blocks to train just those (e.g. along the taskbar); "Whole screen" undoes it.
  - Full calibration keeps your training data. "Clear training" in the control panel removes it
    (click twice to confirm) - useful if you move the camera somewhere new for good.

TRAINING EVERY SITTING POSITION
  Control panel > "Train every sitting position". 108 positions - every mix of distance (normal,
  closer, further, much further), left/right, higher/lower and head turned left/right - most likely
  first. First it records your normal position. Then for each position:
    1. It says how to sit and shows the camera with four bars (distance, left/right, height, turn).
    2. Move until all four bars are green and hold still - the targets start.
    3. Click targets as usual until that position has enough (50/100/300/600 - set in the panel).
       If you drift out of position it pauses and shows the bars again.
  "Skip this position" moves on; Stop (or Esc) ends it. Every position's progress is saved and it
  carries on where you left off next time. 300 per position x 108 positions is about 10 hours in
  total, so do it across many sessions - accuracy improves the whole way.

CLICKING WITH YOUR FINGER
  Look at what you want, then raise ONE finger (like pointing up) beside your face where the
  camera can see it. Lower it again before the next click. A fist or an open hand does nothing.
  With zoom-to-click on, the first raised finger magnifies, the second one clicks.
  Pause/resume finger clicking: the big button at the top of the control panel, the tray menu,
  or Ctrl+Alt+K. A small "Finger clicking paused" label shows while it's off.
  "Finger click test" in the control panel checks the camera can see your finger.

GAZE AI
  Gaze Clicker also runs a pre-trained gaze AI (MobileOne-S0 trained on the Gaze360 dataset,
  MIT licence, github.com/yakhyo/gaze-estimation) on your face, using your graphics card when possible.
  Every calibration trains four models on your eyes (eye physics, eye learned, AI physics,
  AI + eye learned), tests them on dots they didn't see, and keeps the most accurate one.
  The result, with each model's test error, is shown in the control panel after calibrating.

NOTES
  - Works on your main monitor.
  - Everything runs on your computer. No video is saved or sent anywhere.
  - Settings and calibration are stored in %APPDATA%\gaze-clicker.
  - To uninstall: Quit from the tray, delete this folder and the shortcuts.
