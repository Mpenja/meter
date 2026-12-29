"""Set the app version everywhere it appears, so phones pick up the update.

    python tools/release.py 1.2.0 "What changed, in one line"
"""
import datetime, json, re, sys, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
version, notes = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
assert re.fullmatch(r"\d+\.\d+\.\d+", version), "version must look like 1.2.0"
(root / "version.json").write_text(json.dumps(
    {"version": version, "date": datetime.date.today().isoformat(), "notes": notes}, indent=2) + "\n")
for f, pat, rep in [("sw.js", r'const VERSION = "meter-[^"]+";', f'const VERSION = "meter-{version}";'),
                    ("js/app.js", r'const APP_VERSION = "[^"]+";', f'const APP_VERSION = "{version}";')]:
    p = root / f; s = p.read_text(); n = re.subn(pat, rep, s)
    assert n[1] == 1, f"version marker not found in {f}"; p.write_text(n[0])
print("version", version)
