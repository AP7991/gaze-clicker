param([string]$AppDir)
$AppDir = (Resolve-Path $AppDir).Path
$shell = New-Object -ComObject WScript.Shell
$targets = @(
  (Join-Path ([Environment]::GetFolderPath('Desktop')) 'Gaze Clicker.lnk'),
  (Join-Path ([Environment]::GetFolderPath('Programs')) 'Gaze Clicker.lnk')
)
foreach ($t in $targets) {
  $s = $shell.CreateShortcut($t)
  $s.TargetPath = Join-Path $env:WINDIR 'System32\wscript.exe'
  $s.Arguments = '"' + (Join-Path $AppDir 'Start Gaze Clicker.vbs') + '"'
  $s.WorkingDirectory = $AppDir
  $s.IconLocation = (Join-Path $AppDir 'assets\icon.ico') + ',0'
  $s.Description = 'Look to point, double-blink to click'
  $s.Save()
}
