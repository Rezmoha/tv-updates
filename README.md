# TV App Updates (`Rezmoha/tv-updates`)

Public compiled **secret-free** OTA update bundles for personal Samsung Tizen 4.0 TV apps:

- `30nama-tv/` — 30nama TV (`manifest.json` + versioned `bundles/<ver>-<sha>/app.js`, `app.css`)
- `downloadrooz-tv/` — DownloadRooz TV (`manifest.json` + versioned `bundles/<ver>-<sha>/app.js`, `app.css`)
- `telegram-tv/` — Telegram TV (`manifest.json` + versioned `bundles/<ver>-<sha>/app.js`, `app.css`)

## Security & Privacy
- This repository contains **only** compiled, secret-free UI/player code (`app.js`, `app.css`, `manifest.json`).
- **No credentials, API keys, passwords, login tokens, sessions, or `config.json` files are ever stored here.** All secrets live exclusively on the TV inside each app's local `config.json` and private app storage.
- Every bundle is verified by SHA-256 checksum on the TV before activation, written to an inactive A/B slot (`wgt-private/ota/` with IndexedDB fallback), and automatically rolled back if startup fails.

## Mirrors
Each TV app automatically checks these mirrors in order (supporting both instant updates and 2018 Tizen 4.0 trusted CA chains):
1. `https://raw.githubusercontent.com/Rezmoha/tv-updates/main/<app>/manifest.json`
2. `https://cdn.jsdelivr.net/gh/Rezmoha/tv-updates@main/<app>/manifest.json`
3. `https://rezmoha.github.io/tv-updates/<app>/manifest.json`

## Publishing a new update
From the target app's repository after bumping `version` in `public/config.xml` and committing:
```bash
npm run build:ota -- --publish ../tv-updates --notes "Short summary of changes"
```
Then commit and push `Rezmoha/tv-updates`, and purge jsDelivr's manifest cache:
```bash
curl -fsS https://purge.jsdelivr.net/gh/Rezmoha/tv-updates@main/<app>/manifest.json
```
