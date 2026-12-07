# strata-switcher

Host-side HTTP coordinator for swapping [Strata](https://github.com/Niko1221/Strata) runtime profiles on demand when configured as `llama-gate`'s `[switcher]` backend.

Keeping profile switching in this small host daemon lets a containerized `llama-gate` switch models over HTTP (`X-Switcher-Token`) without root privileges or Docker socket access.

## Endpoints

- `GET /health` — liveness probe (`{"status": "ok"}`)
- `GET /status` — active model/profile, live `/v1/models` ID, switching state, and configured models
- `POST /switch` — body `{"model": "<id-or-alias>"}`, protected by `X-Switcher-Token` when `token` is configured

## Setup

1. Copy `config.json.example` to `~/.config/strata-switcher/config.json` (or set `STRATA_SWITCHER_CONFIG`):

   ```sh
   mkdir -p ~/.config/strata-switcher
   cp deploy/strata-switcher/config.json.example ~/.config/strata-switcher/config.json
   chmod 600 ~/.config/strata-switcher/config.json
   ```

2. Edit `~/.config/strata-switcher/config.json`:
   - Set `"token"` to a random shared secret matching `[switcher].token` in `llama-gate.toml`.
   - Set `"listen"` to `"127.0.0.1"` for host-local callers, or the Docker bridge IP when `llama-gate` runs inside a container.
   - Set `"strata_url"` to the host URL where Strata serves `/v1/models`.
   - Define your `"models"` entries with each model's `"id"`, `"profile"`, and optional `"aliases"`.

3. Run directly or via a user systemd service:

   ```sh
   python3 deploy/strata-switcher/strata-switcher.py
   ```

   Environment fallbacks when omitted from `config.json`:
   - `STRATA_SWITCHER_CONFIG` (default `~/.config/strata-switcher/config.json`)
   - `STRATA_SWITCHER_HOST` (default `127.0.0.1`)
   - `STRATA_SWITCHER_PORT` (default `8089`)
   - `STRATA_URL` (default `http://127.0.0.1:8080`)
