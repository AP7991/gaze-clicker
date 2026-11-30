# Gaze Clicker snap helper.
# Reads "x,y,radius" (physical screen pixels) per line on stdin and answers with the point to click:
# the same point if it is already on a clickable control, otherwise the nearest point on the nearest
# clickable control within the radius, or "none".
$ErrorActionPreference = 'SilentlyContinue'

Add-Type -TypeDefinition @"
using System; using System.Runtime.InteropServices;
public static class GazeDpi { [DllImport("user32.dll")] public static extern bool SetProcessDPIAware(); }
"@
[GazeDpi]::SetProcessDPIAware() | Out-Null

Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -AssemblyName WindowsBase

$AE = [System.Windows.Automation.AutomationElement]
$CT = [System.Windows.Automation.ControlType]
$walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
$clickable = @($CT::Button, $CT::Hyperlink, $CT::MenuItem, $CT::ListItem, $CT::TabItem, $CT::CheckBox,
               $CT::RadioButton, $CT::ComboBox, $CT::Edit, $CT::TreeItem, $CT::SplitButton, $CT::DataItem)

function Get-Clickable([double]$x, [double]$y) {
  try { $el = $AE::FromPoint((New-Object System.Windows.Point($x, $y))) } catch { return $null }
  for ($i = 0; $i -lt 3 -and $null -ne $el; $i++) {
    try {
      $t = $el.Current.ControlType
      if ($clickable -contains $t) {
        $r = $el.Current.BoundingRectangle
        if (-not $r.IsEmpty -and $r.Width -gt 0 -and $r.Width -lt 2000) { return $r }
        return $null
      }
      $el = $walker.GetParent($el)
    } catch { return $null }
  }
  return $null
}

function Inside([double]$v, [double]$lo, [double]$hi) {
  if (($hi - $lo) -lt 12) { return ($lo + $hi) / 2 }
  return [Math]::Min([Math]::Max($v, $lo + 6), $hi - 6)
}

[Console]::Out.WriteLine("ready"); [Console]::Out.Flush()

while ($true) {
  $line = [Console]::In.ReadLine()
  if ($null -eq $line) { break }
  $out = "none"
  try {
    $p = $line.Split(',')
    $x = [double]$p[0]; $y = [double]$p[1]; $rad = [double]$p[2]
    $r = Get-Clickable $x $y
    if ($null -ne $r) { $out = "$x,$y" }
    else {
      $found = $false
      foreach ($k in 1..3) {
        $d = $rad * $k / 3
        foreach ($a in 0..7) {
          $ang = $a * [Math]::PI / 4
          $r = Get-Clickable ($x + $d * [Math]::Cos($ang)) ($y + $d * [Math]::Sin($ang))
          if ($null -ne $r) {
            $cx = Inside $x $r.Left $r.Right
            $cy = Inside $y $r.Top $r.Bottom
            $out = "$([Math]::Round($cx)),$([Math]::Round($cy))"
            $found = $true; break
          }
        }
        if ($found) { break }
      }
    }
  } catch { $out = "none" }
  [Console]::Out.WriteLine($out); [Console]::Out.Flush()
}
