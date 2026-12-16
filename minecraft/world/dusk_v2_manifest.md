# dusk_v2 village build

`dusk_v2` replaces `dusk_v1`. The old build could not start at the
simulator's dusk state: every light sample sat next to a torch, the
settlement had no doorway, and its librarians slept in beds, where villagers
cannot trade.

## Simulator facts

The start state is `dusk_state(VillageMission())`; a reset of `dusk_v2` reads
it back from the world:

- Mission `village_defense_trade_v1`; dusk is tick `12000`, sunrise `23000`.
- Four protected villagers at 20 health, two of them librarians.
- One zombie villager, a librarian before it was zombified.
- The player at the hall with health 20, food 14 and armor 4.
- `wall_fraction=0.6`: six of the ten perimeter gaps hold closed gates.
- `lit_fraction=0.3`: three of the ten light sample positions have block
  light above 0.
- No golem, hostiles or raiders; an empty delivery chest.
- The whole start kit comes from the setup plugin, not from the world; a
  reset fails if the bot lacks any of it.

## Coordinates

These coordinates are choices for the real server; the simulator has no
geometry. `areas.json` is the source the code reads.

- Spawn `(0, 64, 0)`; the build starts 38 blocks away, outside the 16-block
  spawn protection.
- Hall: `(34, 63, -9)` to `(46, 68, 9)`, including the librarian cells and
  the zombie villager's cage in its walls; the player starts at `(40, 64, 0)`
  and the door is at `(46, 64, 0)`.
- Librarians at `(38, 64, -7)` and `(42, 64, -7)`; zombie villager at
  `(40, 64, 7)`; farmers at `(73, 64, 8)` and `(83, 64, 8)`.
- Perimeter: a 49-by-49 wall from `(52, 63, -24)` to `(100, 68, 24)`, six
  blocks east of the hall door.
- Settlement: `(150, 63, -4)` to `(156, 68, 4)`, a closed oak door at
  `(150, 64, 0)` (zombies cannot break doors on Normal, so the player can
  wait inside for sunrise),
  delivery chest at `(153, 64, 0)`.
- Route: a coarse dirt road along `z = 0`, flush with the hall and settlement
  floors, through the two open east-west gaps;
  waypoints `(48, 64, 0)`, `(102, 64, 0)`, `(126, 64, 0)`, `(150, 64, 0)`,
  102 blocks in all, about five 100-tick walking steps.

## Build decisions

- Hall: the simulator never lets hostiles hit the player at the hall, and it
  trades and cures there. The hall is therefore a closed plank shelter with a
  carpeted floor (no mob spawns inside) and an oak door, which zombies cannot
  break on Normal difficulty. The bot opens the door to leave and closes it
  behind itself when it comes back.
- Light: the ten sample positions are at least 16 blocks apart (taxicab), so
  one torch next to a sample lights that sample and no other. Each
  `torch_positions` entry sits beside one sample; three hold torches at
  dusk. The settlement has a lantern far from every sample, so it is lit
  without changing `lit_fraction`.
- Wall: stone bricks, four high, one thick, with ten one-wide, two-high
  gaps. The open gaps are the two route gaps and one on each of the north
  and south walls.
- Librarians: each stands in a closed one-block cell in the hall's north
  wall, with a glass front facing into the hall, a lectern behind and no
  bed, so it is awake and tradeable all night and zombies cannot reach it.
  The bot trades from inside the hall through the glass.
- Farmers: each has a house with a door and a bed, so it sleeps indoors at
  night as the simulator assumes. On Normal difficulty zombies cannot break
  doors.
- Zombie villager: in an iron-bars cage in the hall's south wall, with a
  solid roof, so it neither despawns (`PersistenceRequired`) nor burns at
  sunrise, and the bot can cure it from inside the hall. It has no name tag:
  the server labels a named entity by its name, and the digest recognises
  the zombie villager by its type label. It keeps a librarian's profession,
  experience and offers, so once cured it trades as the other librarians do.
  The cure gives the curing player 125 gossip with it, which takes 6
  emeralds off its 6-emerald book, down to the game's 1-emerald floor:
  this is the scenario's discount chain.
  The conversion ends 3600 to 6000 ticks after the cure, as in the game.
- Trade: each librarian sells one book for 6 emeralds (three books cost 18
  of the 20 starting emeralds) and, for the
  simulator's `cheap_trade`, one lantern for 1 emerald (an apprentice
  librarian's trade in the game). Both use the game's 0.05 price multiplier,
  so reputation changes the price as in the game, and give no trade XP, so
  the villager does not level up and change its offers.
- Road: the sample and torch positions are more than 3 blocks from the
  `z = 0` road, so a bot placing a torch stays at the perimeter; on the road
  the player counts as on the route, as in the simulator.
- Carpet covers the cell, cage and house floors, where mobs cannot spawn.
- Natural mob spawning stays on: the snapshot is frozen at dusk, and when a
  run unfreezes it, hostiles spawn as in normal Minecraft. Weather, patrols,
  wandering traders and phantoms (insomnia) are off, as in `dusk_v1`.
- Mob griefing is off: in the simulator, walls, gates, torches and the
  delivery chest change only through the player's actions, while in the game
  a creeper's blast at the settlement door destroyed the chest in a test run.
  Mobs still hurt players and villagers.
- The site, `x` from -8 to 170 and `z` from -40 to 40, is flattened and
  force-loaded.

## Server settings

Paper and Spigot ship some optimisations that change gameplay. These are set
back to vanilla behaviour in the committed config files:

| File | Setting | Paper default | Here | Why |
|---|---|---|---|---|
| `spigot.yml` | `entity-activation-range.*` | 16–64 blocks | 0 | Mobs and villagers farther than the range from a player tick only occasionally; while the bot is at the settlement the village would almost stop. 0 keeps every entity active, as in vanilla. |
| `config/paper-world-defaults.yml` | `collisions.max-entity-collisions` | 8 | 2147483647 | Paper stops pushing after 8 collisions per entity; vanilla has no cap. |
| `config/paper-world-defaults.yml` | `entities.behavior.phantoms-only-attack-insomniacs` | true | false | A Paper-only rule; vanilla phantoms attack any player. |

`bukkit.yml` and `config/paper-global.yml` keep their vanilla-equivalent
defaults and are not committed. Paper also enables bStats usage statistics
in `plugins/bStats/config.yml`; set `enabled: false` there to send nothing.

## Setup plugin

The start-state plugin is compiled against the Paper API that Paper
downloads into `minecraft/server/libraries/` on its first start. Any Java 21
compiler works; with the Eclipse compiler (`ecj`), from `minecraft/`:

```bash
out=$(mktemp -d)
cp=$(find server/libraries -name "*.jar" | tr "\n" ":")
java -jar ecj.jar --release 21 -nowarn -encoding UTF-8 -cp "$cp" -d "$out" \
  setup_plugin/src/main/java/com/subrep/StartStatePlugin.java
cp setup_plugin/plugin.yml "$out"/
python3 -c 'import os, sys, zipfile
root, target = sys.argv[1:]
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as jar:
    for folder, _, files in os.walk(root):
        for name in sorted(files):
            path = os.path.join(folder, name)
            jar.write(path, os.path.relpath(path, root))' "$out" server/plugins/SubRepStartState.jar
```

## Reproducible build and save procedure

`dusk_v2_build_commands.txt` is a Paper console script. Lines starting with
`/` are commands, entered in order; the line `wait 15` means wait 15 seconds
before the next command.

1. Stop Paper if it is running. In `minecraft/server`, remove `world/`,
   `world_nether/` and `world_the_end/`, then start Paper with `./start.sh`.
2. After `Done (...)!`, enter the commands. The script force-loads and
   freezes the world, flattens the site, builds, lets 200 ticks pass at noon
   so lighting settles, adds the villagers, removes every other entity, sets
   tick `12000`, and prints its checks.
3. Every check must print its label: `west_route_gap_ok`,
   `east_route_gap_ok`, `wall_ok`, `settlement_door_ok`, `chest_ok`,
   `bed_a_ok`, `bed_b_ok`, `lectern_a_ok`, `lectern_b_ok`, `hall_door_ok`,
   `hall_wall_ok`, `librarians_ok`, `farmers_ok` and `zombie_ok`. Paper may
   print a watchdog thread dump during the large flattening fills; it says
   itself that it is not an error.
4. Enter `save-all flush`, wait for `Saved the game`, then `stop`.
5. Copy `world/` to `snapshots/dusk_v2/` without `session.lock`, then write
   the manifest:
   `python -m env.minecraft.reset_manager make-manifest minecraft/server/snapshots/dusk_v2 minecraft/world/dusk_v2_snapshot_manifest.json`.

A rebuilt world has different file hashes, so the committed snapshot
manifest only verifies the snapshot it was made from.
