# Meter

Listens to music on your phone and tells you its feel, time signature, key
and tempo. Everything runs in the browser on the phone: no server, no app
store, recordings never leave the device.

**Status:** the detector runs fully in the browser; the phone app is in testing.

| Piece | Status |
|---|---|
| Beat & downbeat networks (`js/downbeat.js`) | ✅ ported, matches Python |
| Bar-counting model (`js/bars.js`) | ✅ ported, matches Python |
| Feel, phrasing, tempo (`js/features.js`, `js/analysis.js`) | ✅ ported: same answers as Python on all 17 test songs |
| Key (`js/key.js`) | ✅ ported, matches Python |
| Phone app (`index.html`, `js/app.js`, `js/worker.js`) | ✅ built, tested in a desktop browser |

## Using it

Open the site in Safari on your iPhone, tap **Share → Add to Home Screen**,
then tap **Listen** and play music. The detector (about 11 MB) downloads on
first use and is then stored on the phone, so it works offline.

If an answer is wrong, tap **Correct it**. **Export** packs your corrected
recordings and answers into a .zip (`recordings/` with `labels.json`) that
`python/test_meter.py recordings` can score directly.

## Releasing an update

Change the code, then set a new version and push to `main`:

```
python tools/release.py 1.2.0 "What changed, in one line"
```

Phones download the update in the background; **Settings → Check for
updates** shows it, and **Restart to update** switches to it.

## Layout

- `index.html`, `js/app.js` — the phone app; `js/worker.js` runs the analysis in the background
- `js/` — the browser analysis code
- `models/` — trained model data exported from [madmom](https://github.com/CPJKU/madmom)
  (beat/downbeat networks: Böck, Krebs & Widmer 2016; key network: Korzeniowski & Widmer 2018)
- `tools/` — scripts that export the models from madmom
- `python/` — the Python prototype the browser version is checked against

## Credits and license

The trained models come from madmom, whose model files are licensed
CC BY-NC-SA 4.0 (non-commercial use). See madmom's license before any
commercial use.
