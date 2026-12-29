# Meter

Listens to music on your phone and tells you its feel, time signature, key
and tempo. Everything runs in the browser on the phone: no server, no app
store, recordings never leave the device.

**Status: work in progress** — porting the Python prototype to the browser.

| Piece | Status |
|---|---|
| Beat & downbeat networks (`js/downbeat.js`) | ✅ ported, matches Python |
| Bar-counting model (`js/bars.js`) | ✅ ported, matches Python |
| Feel, phrasing, tempo (`js/features.js`, `js/analysis.js`) | ✅ ported: same answers as Python on all 17 test songs |
| Key (`js/key.js`) | ✅ ported, matches Python |
| Phone app (GitHub Pages) | to do |

## Layout

- `js/` — the browser analysis code
- `models/` — trained model data exported from [madmom](https://github.com/CPJKU/madmom)
  (beat/downbeat networks: Böck, Krebs & Widmer 2016; key network: Korzeniowski & Widmer 2018)
- `tools/` — scripts that export the models from madmom
- `python/` — the Python prototype the browser version is checked against

## Credits and license

The trained models come from madmom, whose model files are licensed
CC BY-NC-SA 4.0 (non-commercial use). See madmom's license before any
commercial use.
