# Builds app/renderer.js from the template + the tuned code in the browser version (gaze-clicker.html).
import re, sys, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
html = pathlib.Path(sys.argv[1]).read_text()
js = re.search(r'<script type="module">(.*)</script>', html, re.S).group(1)

def between(a, b):
    i = js.index(a); j = js.index(b, i)
    return js[i:j]

core = between("// ---------- measurements", "// ---------- state")
state = between("// ---------- state", "// ---------- blink handling")
blink = between("// ---------- blink handling", "function doClick")
blinkcal = between("// ---------- double-blink calibration", "// ---------- calibration")
cal = between("// ---------- calibration", "// ---------- Shift + arrow keys")
nudge = between("let corrections = []", "const ARROWS")

def rep(s, old, new, count=1):
    assert old in s, f"missing: {old!r}"
    return s.replace(old, new, count)

blink = rep(blink, 'const win = +$("win").value;', "const win = settings.win;")
blink = rep(blink, "!calibrating && model)", "!calibrating && model && !paused)")
blink = rep(blink, "doClick(p.x, p.y);", "onDoubleBlink({ ...p });")
blinkcal = rep(blinkcal, '$("win").value = w; $("winv").textContent = w + "ms";',
               "settings = await G.setSettings({ win: w });")
cal = rep(cal, "dot.style.display = \"block\";\n  const e =", "dot.style.display = settings.mode === \"cursor\" ? \"none\" : \"block\";\n  const e =")

cal = cal.replace("and press Recalibrate", "and press Ctrl+Alt+C").replace("— Recalibrate and blink", "— press Ctrl+Alt+C and blink")
out = (root / "build" / "renderer.template.js").read_text()
for k, v in {"CORE": core, "STATE": state, "BLINK": blink, "BLINKCAL": blinkcal, "CAL": cal,
             "NUDGE": "// ---------- fine-tune nudges (Ctrl+Alt+arrows) ----------\n" + nudge}.items():
    out = rep(out, f"/*@@{k}@@*/", v.rstrip() + "\n")
(root / "app" / "renderer.js").write_text(out)
print("renderer.js", len(out.splitlines()), "lines")
