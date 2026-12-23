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
from the profile's. The first Microsoft login needs a person: run the bot
once by hand in a terminal with the same environment, enter the device code
it prints, and stop it after it spawns. The token is then cached in
`SUBREP_BOT_AUTH_CACHE`. Started by the reset manager, which nobody watches,
the bot exits with that instruction instead of waiting for a code. Its
authenticated JSON API listens only on
`127.0.0.1:25566`. Every request must include `X-SubRep-Token` matching
the required `SUBREP_BOT_TOKEN` environment variable.

Endpoints:

- `POST /observe` returns position, health, food, armor, inventory, light
  samples and `deaths`, the number of times the bot died since it joined; the
  environment treats any death as health 0, because a respawned bot is at full
  health again. The block light at each sample is computed from the blocks
  around it, as the game computes it: the server does not send a bot the light
  changes near it, so light read from the bot's chunks goes stale once a torch
  is placed.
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

The bot spawns at world spawn `(0, 64, 0)`, and the setup plugin moves it to
`(40, 64, 0)`, the hall player start from `minecraft/world/areas.json`. The
hall is a closed shelter with a door at `hall.door`. The bot opens it to leave
and to come back, and closes it behind itself each time; `move_hall` and the
last step of `return_route` end at the player start. `move_perimeter`, and
`build_golem` when the bot is elsewhere, go to the square in front of
`golem_spot`. A gate that `build_gate` puts in a gap the road passes through
is opened and closed the same way on every walk past it, and so is the
settlement's door at `settlement.door`, which keeps mobs out while the bot
waits there for sunrise. On a road step the bot does not stop at a closed
door or gate: it opens it from 3.5 blocks ahead while still walking, goes
straight through and shuts it behind, since a bot that halts at a door at
night is caught there by the mobs following it (every real-night death since
the settlement got its door came at that door). A road step that reaches a
door as its ticks run out passes it before it ends. Only a bot held in the
doorway falls back to stopping, lining up in front of the door and trying
again. While stepping through, the bot aims at the doorway
again on every tick, so a hit that knocks it sideways does not send it on past
the wall. A bot knocked past the settlement door to the outside of its wall
walks back to the door and goes in on its next road step, instead of standing
there. If a mob holds the bot in a doorway, it backs out
and tries again, up to 3 attempts, then shuts the door or gate behind it; the
step is refused with `doorway_blocked`, naming the opening, the attempts,
where the bot stands and, after `mobs near:`, the hostiles within 6 blocks of
it, nearest first (at most 5, each as name, position and distance, or `none`).
A bot that dies during an action lets go of its controls and makes no further
move in it, and the step is refused as `player_died: at <x,y,z> during
<action>`, naming where it died rather than where it respawned, followed by
what it was doing at a door if it was at one (for example `(walking through
150,64,0 on the move)`) and, after `mobs near:`, the hostiles around it as it
died. It never shuts a door on itself: wedged in the frame,
it leaves the door open and the reason ends in `left open`. A bot that barely
moves is given up on early (`walk_through_stalled` after 2 s in a doorway,
`movement_stalled` after 6 s on a pathfinder walk, which may stand still while
it plans), and all the movement in one action shares a 30 s budget
(`action_deadline_exceeded`), so a slow walk is refused before the Python
client's 35 s timeout instead of stopping the night as a broken link. `build_gate` fills
the other gaps first, places each gate from inside the wall and then returns
to that square, so it never ends outside the wall or on the road. `shoot`
fires one arrow at the nearest hostile in the village and is refused in the
hall, whose walls would stop the arrow. The road counts as the route, not the perimeter, so the
light samples and torch spots are kept off it. `buy_book` and `cheap_trade`
take the cheapest offer among the two librarians and, once cured, the former
zombie villager, whose cure discount applies to its own offers only. A
`cheap_trade` reports `book_price`, read from the offers after the trade. The first
`wait` in the hall after the cure reads the offers once and reports `book_price` too,
and a trade whose slot update times out still counts if its item arrived. Movement waits
up to 30 seconds. Requests are limited to 10 per second and bodies
are limited to 1 MB.

## Real village nights

Run these from the repository root in a POSIX shell (WSL on Windows), with
Java 21 and Node 22 on `PATH` and the `dusk_v2` snapshot in
`minecraft/server/snapshots/`. The reset manager starts the server and the
bot itself; only the token has to be set:

```bash
export SUBREP_BOT_TOKEN=$(head -c 24 /dev/urandom | base64 | tr -d '/+=')
# A night and its certification can outlast the default one-hour token.
export SUBREP_BOT_TOKEN_EXPIRES_AT=$(( ($(date +%s) + 12 * 3600) * 1000 ))
export PYTHONPATH=.
python -m env.minecraft.prove_reset                   # resets give one digest
python -m demo.run_village_real_nights --nights 5     # run and certify nights
python -m demo.run_village_real_nights --gaps-only    # compare with the simulator
```

While a night runs, the terminal prints each decision as it is made: the
weights, the options each gate passed or refused, and the pick. Real nights
certify over the MDN weight region W_x, so the pick and the report mark their
certificates "regional W_x": worst case over that region, not an approval under
every possible weighting. With `--weight-store FILE` each situation's region
only grows across nights (and across runs that reuse the file), as in the
simulator's `demo.run_village_night --weight-store`; each night records the
file's sha256 from before it ran. Once the bot has carried out the pick, an
`effect` line follows it: the steps taken, the world's events and the motives
that changed.

To show the same decisions beside a 3D view of the bot, set both variables
before the run (the reset manager passes them to the bot):

```bash
export SUBREP_VIEWER=1
export SUBREP_LIVE_DECISIONS=demo/artifacts/live_decisions.jsonl
```

and open `http://127.0.0.1:3001`. The night runner writes the night to that
file as it goes, one JSON line each: the night's start (snapshot and mission),
each choice with the world state it was made in, each choice's effect with the
state it left, and the night's outcome. It clears the file as each night
starts; a relative path is taken from the repository root by both. The page
(`sidebar.html`) shows the night's progress and outcome, books delivered,
villagers alive and player health; the current decision (situation, the
chosen skill and what it does, why it was chosen, and whether the situation or
the skill changed); the priorities (motive weights) and how they moved since
the last decision; every skill considered with its gate or refusal and score;
the world state and what the skill changed; and the night's earlier decisions.
The bot restarts at each world reset: the page keeps the last decision on
screen and reloads the 3D view once the new bot's view is up.

The 3D view is
[prismarine-viewer](https://github.com/PrismarineJS/prismarine-viewer) on port
3000, installed by `npm ci` with the `canvas` package it needs. It has no
textures for 1.21.8 and falls back to 1.21.4's, so blocks added since show
magenta. The bot refuses to start with `SUBREP_VIEWER=1` if it or
`SUBREP_LIVE_DECISIONS` is missing. The sidebar listens only on `127.0.0.1`.

`env.minecraft.live_verify` reads the same `SUBREP_BOT_TOKEN`. Each night restores the snapshot (about 55 to 75 seconds), then takes
about 9 seconds per step on the local server. A night's files are written to
`demo/artifacts/village_real/` as soon as it ends and its step log to
`minecraft/logs/<run_id>.jsonl`; both folders are ignored by git. An
interrupted run starts again from the first unfinished night. Run nothing
heavy next to it: on a loaded machine the bot can miss Mineflayer's fixed
10-second wait for its chunks, and that reset fails.
