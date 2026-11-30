' Starts Gaze Clicker without a console window.
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
exe = dir & "\node_modules\electron\dist\electron.exe"
If Not fso.FileExists(exe) Then
  MsgBox "Gaze Clicker isn't set up yet. Double-click install.bat in this folder first.", 48, "Gaze Clicker"
  WScript.Quit
End If
sh.CurrentDirectory = dir
sh.Run """" & exe & """ """ & dir & """", 0, False
