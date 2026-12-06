# SubRep Mineflayer bot

Install and start the bot with Node 22:

```bash
npm ci
SUBREP_BOT_TOKEN=test-token-123 node index.js
```

The bot connects to the server named in the server profile
(`minecraft/server/profile.json`, or the path in `SUBREP_SERVER_PROFILE`),
with the profile's login mode and player name, using Minecraft `1.21.8`.
The free profile is `127.0.0.1:25565`, offline login, player `subrep_bot`.
A Microsoft login (the paid server) also needs `SUBREP_BOT_ACCOUNT`, the
account to log in with, and `SUBREP_BOT_AUTH_CACHE`, a token cache directory
outside the repository; the bot stops if the account's player name differs
from the profile's. Its authenticated JSON API listens only on
`127.0.0.1:25566`. Every request must include `X-SubRep-Token` matching
the required `SUBREP_BOT_TOKEN` environment variable.

Endpoints:

- `POST /observe` returns position, health, food, armor, inventory, light
  samples and `deaths`, the number of times the bot died since it joined; the
  environment treats any death as health 0, because a respawned bot is at full
  health again.
- `POST /act` accepts `{"action":"wait"}`, `{"action":"move_hall"}`,
  or `{"action":"move_perimeter"}`.
- `POST /stop` disconnects the bot and exits.
- `GET /health` and `GET /status` report spawn health, the profile's login
  mode and id, and the current run-token expiry.

Requests may include `message_id`, `snapshot_id`, and `world_tick`. A
`message_id` is accepted once per bot run; replayed IDs return HTTP 409.
Responses to enveloped requests echo those fields. The run token expires one
hour after startup, or at `SUBREP_BOT_TOKEN_EXPIRES_AT` when supplied.

Action gate:

| Actions | Response |
| --- | --- |
| `wait`, `move_hall`, `move_perimeter`, `walk_route`, `sprint_route`, `return_route`, `deliver`, `craft_torches`, `place_torch`, `build_gate`, `build_golem`, `buy_book`, `cheap_trade`, `cure_villager`, `set_trade_hotkeys`, `shoot`, `eat` | Working |
| Anything else, such as `fly` | HTTP 400 with `status: "error"` and `reason: "unknown_action"` |

The bot spawns at world spawn `(0, 64, 0)`. `move_hall` targets
`(40, 64, 0)`, the hall player start from `minecraft/world/areas.json`.
`move_perimeter` targets `(68, 64, 1)`, a clear interior point. Movement
waits up to 30 seconds. Requests are limited to 10 per second and bodies
are limited to 1 MB.
