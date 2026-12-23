const http = require("http");
const fs = require("fs");
const mineflayer = require("mineflayer");
const path = require("path");
const { Vec3 } = require("vec3");
const { pathfinder, Movements, goals } = require("mineflayer-pathfinder");

const HOST = "127.0.0.1";
const PORT = 25566;
const TOKEN = process.env.SUBREP_BOT_TOKEN;
const MAX_BODY_BYTES = 1024 * 1024;
const RATE_WINDOW_MS = 1000;
const RATE_LIMIT = 10;
// An /act reply must reach the Python sidecar client before it gives up after
// 35 s (env/minecraft/sidecar_client.py); a later reply stops the night as a
// broken link, so every movement in an action shares this budget.
const ACTION_DEADLINE_MS = 30000;
const MOVE_TIMEOUT_MS = 30000;
const WALK_THROUGH_TIMEOUT_MS = 5000;
// A bot that crosses less than STALL_DISTANCE blocks of ground in a window is
// stuck: STALL_MS when walking straight through a doorway, PATH_STALL_MS on a
// pathfinder walk, which can stand still while it plans (up to 5 s by default).
const STALL_DISTANCE = 0.05;
const STALL_MS = 2000;
const PATH_STALL_MS = 6000;
const DOORWAY_ATTEMPTS = 3;
// A refused doorway names the hostiles within this many blocks of the bot,
// nearest first and at most this many, since the step log counts mobs but
// does not say where they stood.
const DOORWAY_MOB_RADIUS = 6;
const DOORWAY_MOB_LIMIT = 5;
const RUN_TOKEN_EXPIRES_AT = Number(process.env.SUBREP_BOT_TOKEN_EXPIRES_AT || 0) || Date.now() + 3600000;
const AREAS_PATH = path.resolve(__dirname, "../world/areas.json");
const PROFILE_PATH = path.resolve(
  process.env.SUBREP_SERVER_PROFILE || path.join(__dirname, "../server/profile.json"),
);
const PROFILE_FIELDS = ["profile_id", "host", "port", "online_mode", "bot_auth", "bot_username"];

// The server profile is the only place that names the server, its login mode
// and the bot; see env/minecraft/server_profile.py, which validates the same rules.
function loadProfile() {
  let profile;
  try {
    profile = JSON.parse(fs.readFileSync(PROFILE_PATH, "utf8"));
  } catch (error) {
    console.error(`Unable to load the server profile from ${PROFILE_PATH}: ${error.message}`);
    process.exit(1);
  }
  const keys = Object.keys(profile || {}).sort();
  const valid = (
    keys.join(",") === [...PROFILE_FIELDS].sort().join(",")
    && typeof profile.host === "string" && profile.host.length > 0
    && Number.isInteger(profile.port) && profile.port >= 1 && profile.port <= 65535
    && typeof profile.online_mode === "boolean"
    && ["offline", "microsoft"].includes(profile.bot_auth)
    && (!profile.online_mode || profile.bot_auth === "microsoft")
    && /^[A-Za-z0-9_]{3,16}$/.test(profile.bot_username)
  );
  if (!valid) {
    console.error(`Invalid server profile in ${PROFILE_PATH}`);
    process.exit(1);
  }
  return profile;
}

const PROFILE = loadProfile();

function loadRouteWaypoints() {
  let areas;
  try {
    areas = JSON.parse(fs.readFileSync(AREAS_PATH, "utf8"));
  } catch (error) {
    console.error(`Unable to load route waypoints from ${AREAS_PATH}: ${error.message}`);
    process.exit(1);
  }
  const waypoints = areas && areas.route && areas.route.waypoints;
  if (
    !Array.isArray(waypoints)
    || waypoints.length < 2
    || waypoints.some((position) => (
      !Array.isArray(position)
      || position.length !== 3
      || position.some((coordinate) => !Number.isInteger(coordinate))
    ))
    // The road is straight along one z, so the bot walks it facing along x.
    || waypoints.some((position) => position[2] !== waypoints[0][2])
  ) {
    console.error(`Invalid route.waypoints in ${AREAS_PATH}`);
    process.exit(1);
  }
  const torchPositions = areas && areas.torch_positions;
  if (
    !Array.isArray(torchPositions)
    || torchPositions.length === 0
    || torchPositions.some((position) => (
      !Array.isArray(position)
      || position.length !== 3
      || position.some((coordinate) => !Number.isInteger(coordinate))
    ))
  ) {
    console.error(`Invalid torch_positions in ${AREAS_PATH}`);
    process.exit(1);
  }
  const gapPositions = areas && areas.perimeter && areas.perimeter.gap_positions;
  if (
    !Array.isArray(gapPositions)
    || gapPositions.some((position) => (
      !Array.isArray(position)
      || position.length !== 3
      || position.some((coordinate) => !Number.isInteger(coordinate))
    ))
  ) {
    console.error(`Invalid perimeter.gap_positions in ${AREAS_PATH}`);
    process.exit(1);
  }
  const lightSamplePositions = areas && areas.light_sample_positions;
  if (
    !Array.isArray(lightSamplePositions)
    || lightSamplePositions.length === 0
    || lightSamplePositions.some((position) => (
      !Array.isArray(position)
      || position.length !== 3
      || position.some((coordinate) => !Number.isInteger(coordinate))
    ))
  ) {
    console.error(`Invalid light_sample_positions in ${AREAS_PATH}`);
    process.exit(1);
  }
  const golemSpot = areas && areas.golem_spot;
  if (
    !Array.isArray(golemSpot)
    || golemSpot.length !== 3
    || golemSpot.some((coordinate) => !Number.isInteger(coordinate))
  ) {
    console.error(`Invalid golem_spot in ${AREAS_PATH}`);
    process.exit(1);
  }
  const deliveryChest = areas && areas.settlement && areas.settlement.delivery_chest;
  if (
    !Array.isArray(deliveryChest)
    || deliveryChest.length !== 3
    || deliveryChest.some((coordinate) => !Number.isInteger(coordinate))
  ) {
    console.error(`Invalid settlement.delivery_chest in ${AREAS_PATH}`);
    process.exit(1);
  }
  const protectedVillagers = areas && areas.protected_villagers;
  if (
    !Array.isArray(protectedVillagers)
    || protectedVillagers.length < 2
    || protectedVillagers.slice(0, 2).some((villager) => (
      !villager
      || !Array.isArray(villager.position)
      || villager.position.length !== 3
      || villager.position.some((coordinate) => !Number.isInteger(coordinate))
    ))
  ) {
    console.error(`Invalid protected_villagers in ${AREAS_PATH}`);
    process.exit(1);
  }
  const zombieVillager = areas && areas.zombie_villager;
  if (
    !zombieVillager
    || !Array.isArray(zombieVillager.position)
    || zombieVillager.position.length !== 3
    || zombieVillager.position.some((coordinate) => !Number.isInteger(coordinate))
  ) {
    console.error(`Invalid zombie_villager in ${AREAS_PATH}`);
    process.exit(1);
  }
  const hallStart = areas && areas.hall && areas.hall.player_start;
  if (
    !Array.isArray(hallStart)
    || hallStart.length !== 3
    || hallStart.some((coordinate) => !Number.isInteger(coordinate))
  ) {
    console.error(`Invalid hall.player_start in ${AREAS_PATH}`);
    process.exit(1);
  }
  const hallDoor = areas.hall.door;
  const settlementDoor = areas.settlement.door;
  const hallBounds = areas.hall.bounds;
  const villageBounds = areas.village_bounds;
  const isPosition = (value) => (
    Array.isArray(value)
    && value.length === 3
    && value.every((coordinate) => Number.isInteger(coordinate))
  );
  if (!isPosition(hallDoor) || !hallBounds || !isPosition(hallBounds.min) || !isPosition(hallBounds.max)) {
    console.error(`Invalid hall.door or hall.bounds in ${AREAS_PATH}`);
    process.exit(1);
  }
  const settlementBounds = areas.settlement.bounds;
  if (!isPosition(settlementDoor) || !settlementBounds || !isPosition(settlementBounds.min) || !isPosition(settlementBounds.max)) {
    console.error(`Invalid settlement.door or settlement.bounds in ${AREAS_PATH}`);
    process.exit(1);
  }
  if (!villageBounds || !isPosition(villageBounds.min) || !isPosition(villageBounds.max)) {
    console.error(`Invalid village_bounds in ${AREAS_PATH}`);
    process.exit(1);
  }
  const wallLine = areas.perimeter && areas.perimeter.wall_line;
  if (!wallLine || ["west_x", "east_x", "south_z", "north_z"].some((key) => !Number.isInteger(wallLine[key]))) {
    console.error(`Invalid perimeter.wall_line in ${AREAS_PATH}`);
    process.exit(1);
  }
  return {
    waypoints,
    torchPositions,
    gapPositions,
    lightSamplePositions,
    golemSpot,
    deliveryChest,
    librarianPositions: protectedVillagers.slice(0, 2).map((villager) => villager.position),
    zombiePosition: zombieVillager.position,
    hallStart,
    hallDoor,
    settlementDoor,
    settlementBounds,
    hallBounds,
    villageBounds,
    wallLine,
  };
}

const AREAS_DATA = loadRouteWaypoints();
const ROUTE_WAYPOINTS = AREAS_DATA.waypoints;
const TORCH_POSITIONS = AREAS_DATA.torchPositions;
const GAP_POSITIONS = AREAS_DATA.gapPositions;
// The wall gaps the road passes through, west to east.
const ROUTE_GAPS = GAP_POSITIONS
  .filter((position) => (
    position[2] === ROUTE_WAYPOINTS[0][2]
    && ROUTE_WAYPOINTS[0][0] <= position[0]
    && position[0] <= ROUTE_WAYPOINTS[ROUTE_WAYPOINTS.length - 1][0]
  ))
  .sort((left, right) => left[0] - right[0]);
const LIGHT_SAMPLE_POSITIONS = AREAS_DATA.lightSamplePositions;
const GOLEM_SPOT = AREAS_DATA.golemSpot;
const GOLEM_STAND_SPOT = [GOLEM_SPOT[0], GOLEM_SPOT[1], GOLEM_SPOT[2] - 1];
const DELIVERY_CHEST = AREAS_DATA.deliveryChest;
const LIBRARIAN_POSITIONS = AREAS_DATA.librarianPositions;
const ZOMBIE_POSITION = AREAS_DATA.zombiePosition;
const HALL_START = AREAS_DATA.hallStart;
// The square in front of the zombie villager's cage, two blocks toward the hall:
// a potion thrown from there breaks on the bars beside the zombie villager.
const CURE_STAND_SPOT = [
  ZOMBIE_POSITION[0],
  ZOMBIE_POSITION[1],
  ZOMBIE_POSITION[2] + 2 * Math.sign(HALL_START[2] - ZOMBIE_POSITION[2]),
];
const HALL_DOOR = AREAS_DATA.hallDoor;
const SETTLEMENT_DOOR = AREAS_DATA.settlementDoor;
const SETTLEMENT_BOUNDS = AREAS_DATA.settlementBounds;
const HALL_BOUNDS = AREAS_DATA.hallBounds;
const VILLAGE_BOUNDS = AREAS_DATA.villageBounds;
const PERIMETER_WALL_LINE = AREAS_DATA.wallLine;
const HOSTILE_TYPES = new Set([
  "zombie", "skeleton", "spider", "creeper", "enderman", "witch", "slime",
  "cave_spider", "drowned", "husk", "stray", "phantom", "blaze", "ghast",
  "magma_cube", "silverfish", "zombie_pigman", "zombified_piglin",
  "piglin_brute", "hoglin", "zoglin",
]);
const RAIDER_TYPES = new Set([
  "pillager", "vindicator", "evoker", "ravager", "illusioner",
]);

if (!TOKEN) {
  console.error("SUBREP_BOT_TOKEN is required");
  process.exit(1);
}

function botLogin() {
  if (PROFILE.bot_auth === "offline") {
    return { username: PROFILE.bot_username, auth: PROFILE.bot_auth };
  }
  // A Microsoft login uses the account, not the player name; neither the
  // account nor its cached token may live in the repository.
  const account = process.env.SUBREP_BOT_ACCOUNT;
  const cacheDir = process.env.SUBREP_BOT_AUTH_CACHE;
  if (!account || !cacheDir) {
    console.error("A Microsoft login needs SUBREP_BOT_ACCOUNT and SUBREP_BOT_AUTH_CACHE");
    process.exit(1);
  }
  const repoRoot = path.resolve(__dirname, "../..");
  const resolvedCache = path.resolve(cacheDir);
  if (resolvedCache === repoRoot || resolvedCache.startsWith(repoRoot + path.sep)) {
    console.error("SUBREP_BOT_AUTH_CACHE must be outside the repository");
    process.exit(1);
  }
  return {
    username: account,
    auth: "microsoft",
    profilesFolder: resolvedCache,
    // The first sign-in shows a device code for a person to enter. When the
    // reset manager starts the bot nobody can see it, so stop at once and say
    // how to sign in by hand; the cached token is used from then on.
    onMsaCode: (data) => {
      if (!process.stdin.isTTY) {
        console.error(
          "A Microsoft sign-in is needed: run the bot once by hand in a terminal to fill SUBREP_BOT_AUTH_CACHE",
        );
        process.exit(1);
      }
      console.log(data.message);
    },
  };
}

// The 3D view and the decisions sidebar (SUBREP_VIEWER=1), for people watching
// a night. Checked before the bot logs in, like the other start settings.
const VIEWER_PORT = 3000;
const SIDEBAR_PORT = 3001;
let mineflayerViewer = null;
let liveDecisionsPath = null;
if (process.env.SUBREP_VIEWER === "1") {
  if (!process.env.SUBREP_LIVE_DECISIONS) {
    console.error("SUBREP_VIEWER=1 needs SUBREP_LIVE_DECISIONS, the file the night runner appends its decisions to");
    process.exit(1);
  }
  // Relative to the repository root, as the night runner takes it.
  liveDecisionsPath = path.resolve(__dirname, "../..", process.env.SUBREP_LIVE_DECISIONS);
  try {
    ({ mineflayer: mineflayerViewer } = require("prismarine-viewer"));
  } catch (error) {
    if (error.code !== "MODULE_NOT_FOUND") throw error;
    console.error(`SUBREP_VIEWER=1 needs prismarine-viewer: ${error.message.split("\n")[0]} (see README.md)`);
    process.exit(1);
  }
}

const bot = mineflayer.createBot({
  host: PROFILE.host,
  port: PROFILE.port,
  version: "1.21.8",
  ...botLogin(),
});
bot.loadPlugin(pathfinder);

if (mineflayerViewer) {
  // Started on spawn, as prismarine-viewer documents: it needs the bot's world and position.
  bot.once("spawn", () => mineflayerViewer(bot, { port: VIEWER_PORT, firstPerson: false }));
  const decisionsPage = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Village night decisions</title>
  <style>
    * { box-sizing: border-box; }
    html, body { width: 100%; height: 100%; margin: 0; overflow: hidden; background: #111; color: #e8edf2; font: 14px/1.45 system-ui, sans-serif; }
    main { display: flex; width: 100%; height: 100%; }
    iframe { flex: 1; min-width: 0; height: 100%; border: 0; }
    aside { flex: 0 0 380px; width: 380px; height: 100%; overflow-y: auto; padding: 18px; background: #111; border-left: 1px solid #303743; }
    h1 { margin: 0 0 14px; font-size: 19px; }
    h2 { margin: 18px 0 8px; font-size: 13px; text-transform: uppercase; letter-spacing: .08em; color: #aab5c2; }
    .card { padding: 13px; background: #202630; border: 1px solid #333d49; border-radius: 8px; }
    .decision { font-size: 21px; font-weight: 700; }
    .muted, .meta { color: #aab5c2; }
    .chosen { margin-top: 8px; font-size: 16px; }
    .weight { display: grid; grid-template-columns: 1fr 42px; gap: 2px 8px; margin: 9px 0; }
    .bar { grid-column: 1 / -1; height: 6px; overflow: hidden; border-radius: 4px; background: #303743; }
    .bar > i { display: block; height: 100%; background: #65a9ff; }
    .option { margin: 5px 0; padding: 7px 9px; border-radius: 5px; overflow-wrap: anywhere; }
    .passed { color: #9be2ae; background: #183125; }
    .refused { color: #ff9a9a; background: #351f24; }
    #history { max-height: 180px; overflow-y: auto; }
    .history-line { padding: 4px 0; border-bottom: 1px solid #303743; color: #c3ccd6; }
    .effect { margin-top: 8px; color: #c3ccd6; overflow-wrap: anywhere; }
    #status { margin: -8px 0 10px; color: #ff9a9a; }
  </style>
</head>
<body>
  <main>
    <iframe src="http://localhost:${VIEWER_PORT}" title="Prismarine viewer"></iframe>
    <aside>
      <h1>Live decisions</h1>
      <div id="status"></div>
      <div id="latest" class="card muted">Waiting for decision 0...</div>
      <h2>Weights</h2>
      <div id="weights"></div>
      <h2>Passed options</h2>
      <div id="passed" class="muted">—</div>
      <h2>Refused options</h2>
      <div id="refused" class="muted">—</div>
      <h2>History</h2>
      <div id="history" class="muted">—</div>
    </aside>
  </main>
  <script>
    const latest = document.getElementById("latest");
    const weights = document.getElementById("weights");
    const passed = document.getElementById("passed");
    const refused = document.getElementById("refused");
    const history = document.getElementById("history");
    const status = document.getElementById("status");
    const weightNames = ["Safety", "Reputation", "DeadlineSlack", "InventoryValue", "Sustainability", "Infrastructure"];
    let renderedText = null;
    function formatScore(score) {
      return typeof score === "number" ? (score >= 0 ? "+" : "") + score.toFixed(3) : "—";
    }
    // The same words as the runner's "effect" terminal line.
    function formatEffect(effect) {
      if (!effect) return "running…";
      const changes = Object.entries(effect.motive_changes)
        .map(([motive, change]) => motive + " " + formatScore(change)).join(" · ");
      return effect.steps + " steps · " + (effect.events.join(", ") || "no events") + " · " + (changes || "no motive change");
    }
    function renderOptions(container, options, isPassed) {
      container.replaceChildren();
      if (!options.length) {
        container.textContent = isPassed ? "passed: none" : "refused: none";
        container.className = "muted";
        return;
      }
      container.className = "";
      for (const option of options) {
        const row = document.createElement("div");
        row.className = "option " + (isPassed ? "passed" : "refused");
        row.textContent = isPassed
          ? option.name + " · " + (option.gate || "—") + " · " + formatScore(option.score)
          : option.name + " · " + formatScore(option.score);
        container.appendChild(row);
      }
    }
    function render(rows) {
      // Each choice is a line, and its effect a later line with the same index.
      const decisions = rows.filter((row) => !row.effect);
      const effects = new Map(rows.filter((row) => row.effect).map((row) => [row.index, row.effect]));
      if (!decisions.length) {
        latest.textContent = "Waiting for decision 0...";
        latest.className = "card muted";
        weights.replaceChildren();
        passed.textContent = "—";
        refused.textContent = "—";
        history.textContent = "—";
        return;
      }
      const current = decisions[decisions.length - 1];
      latest.className = "card";
      latest.replaceChildren();
      const heading = document.createElement("div");
      heading.className = "decision";
      heading.textContent = "Night " + current.night + " · decision " + current.index;
      const meta = document.createElement("div");
      meta.className = "meta";
      meta.textContent = current.phase + " · tick " + current.tick;
      const chosen = document.createElement("div");
      chosen.className = "chosen";
      chosen.textContent = current.chosen_gate === null
        ? current.chosen + " (no certified skill beats waiting)"
        : current.chosen + " · " + current.chosen_gate + " over " + current.over + " · " + formatScore(current.chosen_score);
      const effect = document.createElement("div");
      effect.className = "effect";
      effect.textContent = "Effect: " + formatEffect(effects.get(current.index));
      latest.append(heading, meta, chosen, effect);

      weights.replaceChildren();
      for (const name of weightNames) {
        const value = current.weights[name];
        const row = document.createElement("div");
        row.className = "weight";
        const label = document.createElement("span");
        label.textContent = name;
        const number = document.createElement("span");
        number.className = "meta";
        number.textContent = value.toFixed(2);
        const track = document.createElement("div");
        track.className = "bar";
        const fill = document.createElement("i");
        fill.style.width = Math.max(0, Math.min(100, value * 100)) + "%";
        track.appendChild(fill);
        row.append(label, number, track);
        weights.appendChild(row);
      }
      renderOptions(passed, current.passed || [], true);
      renderOptions(refused, current.refused || [], false);
      history.replaceChildren();
      const previous = decisions.slice(0, -1).reverse();
      if (!previous.length) {
        history.textContent = "—";
        history.className = "muted";
      } else {
        history.className = "";
        for (const decision of previous) {
          const line = document.createElement("div");
          line.className = "history-line";
          line.textContent = decision.index + " · " + decision.phase + " · " + decision.chosen
            + " · " + formatEffect(effects.get(decision.index));
          history.appendChild(line);
        }
      }
    }
    async function poll() {
      try {
        const response = await fetch("/decisions", { cache: "no-store" });
        if (!response.ok) throw new Error("HTTP " + response.status);
        const text = (await response.text()).trim();
        // Compared by content, not line count: a new night clears the file and refills it.
        if (text !== renderedText) {
          render(text ? text.split(/\\r?\\n/).filter(Boolean).map((line) => JSON.parse(line)) : []);
          renderedText = text;
        }
        status.textContent = "";
      } catch (error) {
        // Shown, so a stale sidebar is never mistaken for the live one.
        status.textContent = "Unable to load live decisions: " + error.message;
      }
    }
    poll();
    setInterval(poll, 1000);
  </script>
</body>
</html>`;
  http.createServer((request, response) => {
    if (request.method === "GET" && request.url === "/") {
      response.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      response.end(decisionsPage);
      return;
    }
    if (request.method === "GET" && request.url === "/decisions") {
      fs.readFile(liveDecisionsPath, "utf8", (error, contents) => {
        if (error && error.code === "ENOENT") {
          response.writeHead(200, { "Content-Type": "application/x-ndjson" });
          response.end();
          return;
        }
        if (error) {
          response.writeHead(500, { "Content-Type": "text/plain; charset=utf-8" });
          response.end(`Unable to read live decisions: ${error.message}`);
          return;
        }
        response.writeHead(200, { "Content-Type": "application/x-ndjson" });
        response.end(contents);
      });
      return;
    }
    response.writeHead(404);
    response.end();
  }).listen(SIDEBAR_PORT, HOST, () => {
    console.log(`Decisions sidebar on http://${HOST}:${SIDEBAR_PORT}, showing ${liveDecisionsPath}`);
  });
}

let movements;
let stopping = false;
const requestTimes = [];
const seenMessageIds = new Set();
const raidBossBars = new Set();
// Deaths since this bot joined. A respawned bot has full health again, so the
// observation reports deaths and the environment treats any as health 0.
let deaths = 0;
// Where the bot last died: read before it respawns, so a step it died in can
// name the spot rather than the respawn point.
let lastDeathAt = null;
bot.on("death", () => {
  deaths += 1;
  lastDeathAt = formatPosition(bot.entity.position);
  // A dead bot's action is over: let go of the controls and the pathfinder so
  // it does not walk on from the respawn point.
  for (const control of ["forward", "sprint", "jump"]) {
    bot.setControlState(control, false);
  }
  bot.pathfinder.stop();
});
let pendingBookTrade = null;
let fastTrading = false;
let curedPriceRead = false;

// The server sends an attribute's base value and its modifiers separately; worn
// armour arrives only as modifiers, so the total is computed as the game does:
// add values, then add multiples of that base, then multiply the total.
function attributeTotal(attribute) {
  const modifiers = attribute.modifiers || [];
  let base = attribute.value;
  for (const modifier of modifiers) {
    if (modifier.operation === 0) base += modifier.amount;
  }
  let total = base;
  for (const modifier of modifiers) {
    if (modifier.operation === 1) total += base * modifier.amount;
  }
  for (const modifier of modifiers) {
    if (modifier.operation === 2) total *= 1 + modifier.amount;
  }
  return total;
}

// The server sends light changes only to players whose view ends at the
// changed chunk, because a game client works out the rest itself; the light a
// bot holds therefore goes stale once a torch is placed. The bot computes block
// light as the game does instead: from each light source the level drops by the
// opacity of every block it enters, and by at least 1, so opaque blocks stop it.
// Emission is the block's default; blocks lit only in some states, such as a
// lit furnace, are not in the village.
const MAX_LIGHT = 15;

function lightProperties(x, y, z) {
  const stateId = bot.world.getBlockStateId(blockPosition(x, y, z));
  const block = stateId === null || stateId === undefined ? null : bot.registry.blocksByStateId[stateId];
  if (!block) {
    throw new Error(`Block data is unavailable at (${x}, ${y}, ${z})`);
  }
  return { emit: block.emitLight || 0, opacity: block.filterLight || 0 };
}

// Block light at (x, y, z): a search outward from the block, by the light a
// source would lose on the way, keeping the brightest source it reaches.
function blockLightAt(x, y, z) {
  const lost = new Map([[`${x},${y},${z}`, 0]]);
  const buckets = Array.from({ length: MAX_LIGHT }, () => []);
  buckets[0].push([x, y, z]);
  let light = 0;
  for (let loss = 0; loss < MAX_LIGHT; loss += 1) {
    for (const [cx, cy, cz] of buckets[loss]) {
      if (lost.get(`${cx},${cy},${cz}`) !== loss) {
        continue;
      }
      const { emit, opacity } = lightProperties(cx, cy, cz);
      light = Math.max(light, emit - loss);
      // Light from farther blocks enters this one on its way here.
      const next = loss + Math.max(1, opacity);
      if (next >= MAX_LIGHT) {
        continue;
      }
      for (const [dx, dy, dz] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
        const key = `${cx + dx},${cy + dy},${cz + dz}`;
        if (!lost.has(key) || lost.get(key) > next) {
          lost.set(key, next);
          buckets[next].push([cx + dx, cy + dy, cz + dz]);
        }
      }
    }
  }
  return light;
}

function observation() {
  if (!bot.entity) {
    throw new Error("bot is not spawned");
  }
  const position = bot.entity.position;
  const attributes = bot.entity.attributes || {};
  const armorAttribute = (
    attributes["generic.armor"] || attributes["minecraft:armor"]
  );
  const effects = Object.entries(bot.entity.effects || {}).map(([id, effect]) => {
    const definition = bot.registry.effects[Number(id)];
    if (!definition) {
      throw new Error(`Unknown player effect id: ${id}`);
    }
    const effectName = definition.name.replace(/([a-z0-9])([A-Z])/g, "$1_$2").toLowerCase();
    return {
      effect_id: `minecraft:${effectName}`,
      amplifier: effect.amplifier,
      duration_ticks: effect.duration,
    };
  });
  const lightSamples = LIGHT_SAMPLE_POSITIONS.map((samplePosition) => (
    { position: samplePosition, light: blockLightAt(...samplePosition) }
  ));
  return {
    status: "ok",
    position: [Math.floor(position.x), Math.floor(position.y), Math.floor(position.z)],
    health: bot.health,
    food: bot.food,
    armor: armorAttribute ? attributeTotal(armorAttribute) : 0,
    deaths,
    effects,
    light_samples: lightSamples,
    raid_active: raidBossBars.size > 0,
    fast_trading: fastTrading,
    pending_book_trade: Boolean(pendingBookTrade),
    inventory: bot.inventory.items().map((item) => ({
      id: item.name,
      count: item.count,
    })),
  };
}

function sendJson(response, statusCode, payload) {
  const body = JSON.stringify(payload);
  response.writeHead(statusCode, {
    "Content-Type": "application/json",
    "Content-Length": Buffer.byteLength(body),
  });
  response.end(body);
}

function authorized(request) {
  return request.headers["x-subrep-token"] === TOKEN && Date.now() < RUN_TOKEN_EXPIRES_AT;
}

function envelope(payload, body) {
  if (!body || typeof body.message_id !== "string") {
    return payload;
  }
  return Object.assign(
    {
      message_id: body.message_id,
      snapshot_id: body.snapshot_id || null,
      world_tick: body.world_tick == null ? null : body.world_tick,
    },
    payload,
  );
}

let boundSnapshotId = null;
let lastWorldTick = -1;
let lastMessageSequence = 0;

function validateEnvelope(body) {
  if (
    !body
    || typeof body.message_id !== "string"
    || typeof body.snapshot_id !== "string"
    || !/^[A-Za-z0-9][A-Za-z0-9_-]*$/.test(body.snapshot_id)
    || !Number.isSafeInteger(body.world_tick)
    || body.world_tick < 0
  ) {
    return "invalid_envelope";
  }
  const sequenceMatch = /-(?:observe|act)-(\d+)$/.exec(body.message_id);
  if (!sequenceMatch) {
    return "invalid_message_id";
  }
  const sequence = Number(sequenceMatch[1]);
  if (!Number.isSafeInteger(sequence) || sequence <= lastMessageSequence) {
    return "out_of_order_message";
  }
  if (boundSnapshotId !== null && body.snapshot_id !== boundSnapshotId) {
    return "wrong_snapshot";
  }
  if (body.world_tick < lastWorldTick) {
    return "stale_world_tick";
  }
  boundSnapshotId = body.snapshot_id;
  lastWorldTick = body.world_tick;
  lastMessageSequence = sequence;
  return null;
}

function rateAllowed() {
  const now = Date.now();
  while (requestTimes.length && requestTimes[0] <= now - RATE_WINDOW_MS) {
    requestTimes.shift();
  }
  if (requestTimes.length >= RATE_LIMIT) {
    return false;
  }
  requestTimes.push(now);
  return true;
}

function readBody(request) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let tooLarge = false;
    request.on("data", (chunk) => {
      if (tooLarge) {
        return;
      }
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        tooLarge = true;
        reject(Object.assign(new Error("request body too large"), { statusCode: 413 }));
        return;
      }
      chunks.push(chunk);
    });
    request.on("end", () => {
      if (tooLarge) {
        return;
      }
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}"));
      } catch {
        reject(Object.assign(new Error("invalid_json"), { statusCode: 400 }));
      }
    });
    request.on("error", reject);
  });
}

bot._client.on("boss_bar", (packet) => {
  const id = String(packet.entityUUID);
  if (packet.action === 1) {
    raidBossBars.delete(id);
  } else if (packet.action === 0 || packet.action === 3) {
    const title = JSON.stringify(packet.title || "").toLowerCase();
    if (title.includes("raid")) {
      raidBossBars.add(id);
    } else {
      raidBossBars.delete(id);
    }
  }
});

let actionDeadline = Infinity;
// Deaths when the current /act began; any more means the bot died during it.
let actionStartDeaths = 0;

function diedDuringAction() {
  return deaths > actionStartDeaths;
}

// The time left for the current /act, capped at `ms`; none once the bot has
// died in it, so every later movement in the action is refused at once.
function budget(ms) {
  if (diedDuringAction()) {
    return 0;
  }
  return Math.min(ms, actionDeadline - Date.now());
}

// A step the bot died in is refused as a death, whatever the action reported,
// since the action went on from the respawn point or not at all.
function afterAction(result, action) {
  return diedDuringAction()
    ? { status: "error", reason: `player_died: at ${lastDeathAt} during ${action}` }
    : result;
}

function formatPosition(position) {
  return `${position.x.toFixed(1)},${position.y.toFixed(1)},${position.z.toFixed(1)}`;
}

// The hostiles and raiders within DOORWAY_MOB_RADIUS of the bot, nearest first,
// as "name x,y,z (distance)", or "none".
function mobsNear() {
  const here = bot.entity.position;
  const mobs = Object.values(bot.entities)
    .filter((entity) => HOSTILE_TYPES.has(entity.name) || RAIDER_TYPES.has(entity.name))
    .map((entity) => ({ entity, distance: entity.position.distanceTo(here) }))
    .filter(({ distance }) => distance <= DOORWAY_MOB_RADIUS)
    .sort((left, right) => left.distance - right.distance)
    .slice(0, DOORWAY_MOB_LIMIT);
  if (mobs.length === 0) {
    return "none";
  }
  return mobs
    .map(({ entity, distance }) => `${entity.name} ${formatPosition(entity.position)} (${distance.toFixed(1)})`)
    .join(", ");
}

function deadlineExceeded() {
  return { status: "error", reason: "action_deadline_exceeded" };
}

// Call onStall once the bot has crossed less than STALL_DISTANCE of ground in a window.
function watchStall(windowMs, onStall) {
  let last = { x: bot.entity.position.x, z: bot.entity.position.z };
  return setInterval(() => {
    const here = bot.entity.position;
    if (Math.hypot(here.x - last.x, here.z - last.z) < STALL_DISTANCE) {
      onStall();
    }
    last = { x: here.x, z: here.z };
  }, windowMs);
}

// Walk to `goal` with the pathfinder, giving up when stuck, out of time or without a path.
function followGoal(goal) {
  if (!movements) {
    throw new Error("bot is not ready");
  }
  const timeLeft = budget(MOVE_TIMEOUT_MS);
  if (timeLeft <= 0) {
    return Promise.resolve(deadlineExceeded());
  }
  return new Promise((resolve) => {
    const timeout = setTimeout(() => {
      cleanup();
      resolve(timeLeft < MOVE_TIMEOUT_MS ? deadlineExceeded() : { status: "error", reason: "movement_timeout" });
    }, timeLeft);
    const stall = watchStall(PATH_STALL_MS, () => {
      cleanup();
      resolve({ status: "error", reason: "movement_stalled" });
    });
    const onGoalReached = () => {
      cleanup();
      resolve(observation());
    };
    const onPathUpdate = (result) => {
      if (result.status === "noPath") {
        cleanup();
        resolve({ status: "error", reason: "no_path" });
      }
    };
    function cleanup() {
      clearTimeout(timeout);
      clearInterval(stall);
      bot.removeListener("goal_reached", onGoalReached);
      bot.removeListener("path_update", onPathUpdate);
      bot.pathfinder.stop();
    }
    bot.once("goal_reached", onGoalReached);
    bot.on("path_update", onPathUpdate);
    bot.pathfinder.setMovements(movements);
    bot.pathfinder.setGoal(goal);
  });
}

function moveTo(x, y, z) {
  const position = bot.entity.position;
  if (
    Math.floor(position.x) === x
    && Math.floor(position.y) === y
    && Math.floor(position.z) === z
  ) {
    return observation();
  }
  return followGoal(new goals.GoalBlock(x, y, z));
}

function nextRouteWaypoint() {
  const currentX = Math.floor(bot.entity.position.x);
  return ROUTE_WAYPOINTS.find((position) => position[0] > currentX);
}

// The way back walks the route waypoints in reverse, then on to the hall.
function previousRouteWaypoint() {
  const currentX = Math.floor(bot.entity.position.x);
  const behind = ROUTE_WAYPOINTS.filter((position) => position[0] < currentX);
  if (behind.length > 0) {
    return behind[behind.length - 1];
  }
  return HALL_START[0] < currentX ? HALL_START : undefined;
}

function insideBounds(bounds) {
  const position = bot.entity.position;
  const x = Math.floor(position.x);
  const z = Math.floor(position.z);
  return (
    bounds.min[0] <= x && x <= bounds.max[0]
    && bounds.min[2] <= z && z <= bounds.max[2]
  );
}

function insideHall() {
  return insideBounds(HALL_BOUNDS);
}

function isDoorOrGate(block) {
  return Boolean(block && block.name && (block.name.endsWith("_door") || block.name.endsWith("_fence_gate")));
}

function isClosedGate(position) {
  const block = bot.blockAt(blockPosition(...position));
  return Boolean(
    block && block.name && block.name.endsWith("_fence_gate")
    && String(block.getProperties().open) !== "true",
  );
}

async function setOpening(position, open) {
  const block = bot.blockAt(blockPosition(...position));
  if (!isDoorOrGate(block)) {
    return { status: "error", reason: `no_door_or_gate_at_${position.join("_")}` };
  }
  if ((String(block.getProperties().open) === "true") !== open) {
    await bot.activateBlock(block);
  }
  return { status: "ok" };
}

// Walk straight into the block at (x, z). Pathfinding treats doors and gates
// as walls even when they are open, so the bot steps through them by itself.
function walkStraightTo(x, y, z) {
  const timeLeft = budget(WALK_THROUGH_TIMEOUT_MS);
  if (timeLeft <= 0) {
    return Promise.resolve(deadlineExceeded());
  }
  return new Promise((resolve) => {
    let done = false;
    let timer = null;
    let stall = null;
    const finish = (result) => {
      if (done) {
        return;
      }
      done = true;
      clearTimeout(timer);
      clearInterval(stall);
      bot.removeListener("physicsTick", check);
      bot.setControlState("forward", false);
      bot.setControlState("jump", false);
      resolve(result);
    };
    function check() {
      const position = bot.entity.position;
      if (Math.floor(position.x) === x && Math.floor(position.z) === z) {
        finish(observation());
        return;
      }
      // A hit knocks the bot sideways; aiming again each tick keeps it heading
      // into the doorway instead of walking on past the wall. The next tick aims
      // again, so one aim that fails changes nothing and need not stop the walk.
      bot.lookAt(new Vec3(x + 0.5, position.y, z + 0.5), true).catch(() => {});
    }
    timer = setTimeout(() => finish(
      timeLeft < WALK_THROUGH_TIMEOUT_MS ? deadlineExceeded() : { status: "error", reason: "walk_through_timeout" },
    ), timeLeft);
    stall = watchStall(STALL_MS, () => finish({ status: "error", reason: "walk_through_stalled" }));
    bot.lookAt(new Vec3(x + 0.5, bot.entity.position.y, z + 0.5), true).then(() => {
      if (done) {
        return;
      }
      bot.on("physicsTick", check);
      bot.setControlState("forward", true);
      // The hall's carpet is a sixteenth of a block above the doorway, and the
      // bot's physics does not step up such an edge, so it hops through.
      bot.setControlState("jump", true);
      check();
    });
  });
}

function inOpening(position) {
  const here = bot.entity.position;
  return Math.floor(here.x) === position[0] && Math.floor(here.z) === position[2];
}

// Go through the door or gate at `position` along x (`direction` +1 is east)
// and close it behind, as a player does, so no mob follows through.
async function passOpening(position, direction) {
  const [x, y, z] = position;
  const approach = [x - direction, y, z];
  const before = await moveTo(...approach);
  if (before.status !== "ok") {
    return before;
  }
  const opened = await setOpening(position, true);
  if (opened.status !== "ok") {
    return opened;
  }
  let after = null;
  let attempts = 0;
  while (attempts < DOORWAY_ATTEMPTS) {
    attempts += 1;
    after = await walkStraightTo(x + direction, y, z);
    if (after.status === "ok" || after.reason === "action_deadline_exceeded") {
      break;
    }
    if (attempts < DOORWAY_ATTEMPTS) {
      // A mob can push the bot off line in the doorway: back out and line up again.
      await walkStraightTo(...approach);
    }
  }
  // Never shut the door on the bot itself: back out of the doorway first. A bot
  // that cannot leaves it open, since a door shut on it traps it in the frame.
  if (inOpening(position)) {
    await walkStraightTo(...approach);
  }
  const trapped = inOpening(position);
  // Otherwise shut it even when the bot is stuck: an open door lets mobs
  // through, and the next route step finds the closed opening and passes again.
  const closed = trapped ? { status: "ok" } : await setOpening(position, false);
  if (after.status !== "ok") {
    return {
      status: "error",
      reason: `doorway_blocked: ${position.join(",")} after ${attempts} attempts at `
        + `${formatPosition(bot.entity.position)}${trapped ? ", left open" : ""} (${after.reason}); `
        + `mobs near: ${mobsNear()}`,
    };
  }
  return closed;
}

// The hall is the simulator's protected place: a closed shelter that the bot
// enters and leaves through its door, closing it behind itself.
async function leaveHall() {
  return insideHall() ? passOpening(HALL_DOOR, 1) : { status: "ok" };
}

// Between the hall and the perimeter the only way is the road's west wall gap;
// once a gate closes it, the bot opens and closes that gate on the way.
async function crossWestRouteGap(direction) {
  const gap = ROUTE_GAPS[0];
  const onFarSide = direction > 0 ? bot.entity.position.x < gap[0] : bot.entity.position.x >= gap[0] + 1;
  return onFarSide && isClosedGate(gap) ? passOpening(gap, direction) : { status: "ok" };
}

async function enterHall() {
  if (!insideHall()) {
    const crossed = await crossWestRouteGap(-1);
    if (crossed.status !== "ok") {
      return crossed;
    }
    const entered = await passOpening(HALL_DOOR, -1);
    if (entered.status !== "ok") {
      return entered;
    }
  }
  return moveTo(...HALL_START);
}

async function movePerimeter() {
  const left = await leaveHall();
  if (left.status !== "ok") {
    return left;
  }
  const crossed = await crossWestRouteGap(1);
  if (crossed.status !== "ok") {
    return crossed;
  }
  return moveTo(...GOLEM_STAND_SPOT);
}

function isClosedOpening(position) {
  const block = bot.blockAt(blockPosition(...position));
  return isDoorOrGate(block) && String(block.getProperties().open) !== "true";
}

// The nearest closed gate or door the road passes through ahead of the bot.
// The settlement's door shuts mobs out while the bot waits there for sunrise.
function closedRouteGateAhead(direction) {
  const x = bot.entity.position.x;
  const ahead = [...ROUTE_GAPS, SETTLEMENT_DOOR]
    .filter((gap) => (direction > 0 ? gap[0] > x : gap[0] + 1 < x) && isClosedOpening(gap));
  return direction > 0 ? ahead[0] : ahead[ahead.length - 1];
}

async function moveRoute(sprint, chooseWaypoint = nextRouteWaypoint) {
  const waypoint = chooseWaypoint();
  if (!waypoint) {
    // Past the last waypoint but outside the settlement, as after a mob knocks
    // the bot along its wall at the door: go back to the door and in.
    if (chooseWaypoint === nextRouteWaypoint && !insideBounds(SETTLEMENT_BOUNDS)) {
      const entered = await passOpening(SETTLEMENT_DOOR, 1);
      return entered.status === "ok" ? observation() : entered;
    }
    return observation();
  }
  if (waypoint === HALL_START) {
    return enterHall();
  }
  const age = bot.time && bot.time.age;
  if (!Number.isSafeInteger(age)) {
    return { status: "error", reason: "server_tick_unavailable" };
  }
  // Leaving the hall and passing gates are part of the step's 100 ticks.
  const startAge = bot.time.age;
  const direction = waypoint[0] + 0.5 >= bot.entity.position.x ? 1 : -1;
  const left = await leaveHall();
  if (left.status !== "ok") {
    return left;
  }
  for (;;) {
    const gate = closedRouteGateAhead(direction);
    // Aim at the waypoint block's centre so the bot passes through one-wide gaps.
    await bot.lookAt(new Vec3(waypoint[0] + 0.5, bot.entity.position.y, waypoint[2] + 0.5), true);
    bot.setControlState("forward", true);
    bot.setControlState("sprint", sprint);
    let outcome;
    try {
      const timeLeft = budget(MOVE_TIMEOUT_MS);
      if (timeLeft <= 0) {
        return deadlineExceeded();
      }
      outcome = await walkUntil(
        startAge,
        100,
        () => Boolean(gate) && direction * (gate[0] + 0.5 - bot.entity.position.x) <= 1.5,
        timeLeft,
      );
    } catch (error) {
      return { status: "error", reason: `route_tick_wait_failed: ${error.message}` };
    } finally {
      bot.setControlState("forward", false);
      bot.setControlState("sprint", false);
    }
    if (outcome === "ticks") {
      return observation();
    }
    const passed = await passOpening(gate, direction);
    if (passed.status !== "ok") {
      return passed;
    }
    // A waypoint in a doorway is behind the bot once it is through.
    if (direction * (waypoint[0] + 0.5 - bot.entity.position.x) <= 0) {
      return observation();
    }
  }
}

// Resolve with "ticks" once `ticks` server ticks have passed since startAge,
// or with "arrived" as soon as arrived() holds.
function walkUntil(startAge, ticks, arrived, timeoutMs) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      cleanup();
      reject(new Error(`timed out waiting for ${ticks} server ticks`));
    }, timeoutMs);
    const check = () => {
      if (Number.isSafeInteger(bot.time.age) && bot.time.age - startAge >= ticks) {
        cleanup();
        resolve("ticks");
      } else if (arrived()) {
        cleanup();
        resolve("arrived");
      }
    };
    function cleanup() {
      clearTimeout(timer);
      bot.removeListener("time", check);
      bot.removeListener("physicsTick", check);
    }
    bot.on("time", check);
    bot.on("physicsTick", check);
    check();
  });
}

function waitForServerTicks(startAge, ticks, timeoutMs) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      cleanup();
      reject(new Error(`timed out waiting for ${ticks} server ticks`));
    }, timeoutMs);
    const onTime = () => {
      if (Number.isSafeInteger(bot.time.age) && bot.time.age - startAge >= ticks) {
        cleanup();
        resolve();
      }
    };
    function cleanup() {
      clearTimeout(timer);
      bot.removeListener("time", onTime);
    }
    bot.on("time", onTime);
    onTime();
  });
}

function inventoryCount(name) {
  return bot.inventory.items()
    .filter((item) => item.name === name)
    .reduce((total, item) => total + item.count, 0);
}

function blockPosition(x, y, z) {
  return new Vec3(x, y, z);
}

function moveNear(x, y, z, radius) {
  const target = blockPosition(x, y, z);
  if (bot.entity.position.distanceTo(target) <= radius) {
    return observation();
  }
  return followGoal(new goals.GoalNear(x, y, z, radius));
}

async function craftTorches() {
  if (inventoryCount("stick") < 1) {
    return { status: "error", reason: "missing_stick" };
  }
  const fuelName = inventoryCount("charcoal") > 0 ? "charcoal" : "coal";
  if (inventoryCount(fuelName) < 1) {
    return { status: "error", reason: "missing_fuel" };
  }
  const torchId = bot.registry.itemsByName.torch.id;
  const fuelId = bot.registry.itemsByName[fuelName].id;
  const recipes = bot.recipesFor(torchId, null, 1, null);
  const recipe = recipes.find((candidate) => (
    (candidate.ingredients || []).some((ingredient) => (
      ingredient.id === fuelId
      && (fuelName === "charcoal" ? ingredient.metadata === 1 : ingredient.metadata !== 1)
    )) || (candidate.inShape || []).some((row) => row.some((ingredient) => (
      ingredient.id === fuelId
      && (fuelName === "charcoal" ? ingredient.metadata === 1 : ingredient.metadata !== 1)
    )))
  )) || recipes[0];
  if (!recipe) {
    return { status: "error", reason: "no_torch_recipe" };
  }
  await bot.craft(recipe, 1, null);
  return observation();
}

async function placeTorch() {
  if (inventoryCount("torch") < 1) {
    return { status: "error", reason: "missing_torch" };
  }
  const current = bot.entity.position;
  const candidates = TORCH_POSITIONS
    .map((position) => ({
      position,
      distance: current.distanceTo(blockPosition(position[0], position[1], position[2])),
    }))
    .sort((left, right) => left.distance - right.distance);
  for (const candidate of candidates) {
    const [x, y, z] = candidate.position;
    const target = bot.blockAt(blockPosition(x, y, z));
    const support = bot.blockAt(blockPosition(x, y - 1, z));
    if (
      !target
      || target.name !== "air"
      || !support
      || support.boundingBox !== "block"
    ) {
      continue;
    }
    const movement = await moveNear(x, y, z, 3);
    if (movement.status !== "ok") {
      continue;
    }
    const placedTarget = bot.blockAt(blockPosition(x, y, z));
    const placedSupport = bot.blockAt(blockPosition(x, y - 1, z));
    if (
      !placedTarget
      || placedTarget.name !== "air"
      || !placedSupport
      || placedSupport.boundingBox !== "block"
    ) {
      continue;
    }
    const torch = bot.inventory.items().find((item) => item.name === "torch");
    if (!torch) {
      return { status: "error", reason: "missing_torch" };
    }
    try {
      await bot.equip(torch, "hand");
      await bot.placeBlock(placedSupport, new Vec3(0, 1, 0));
      return observation();
    } catch (error) {
      console.error(
        `Unable to place torch at (${x}, ${y}, ${z}) on ${placedSupport.name}: ${error.message}`,
      );
    }
  }
  return { status: "error", reason: "no_placeable_torch_position" };
}

// The block just inside the perimeter wall from the gap at (x, z).
function insideWall(x, z) {
  const line = PERIMETER_WALL_LINE;
  if (x === line.west_x) return [x + 1, z];
  if (x === line.east_x) return [x - 1, z];
  if (z === line.south_z) return [x, z + 1];
  if (z === line.north_z) return [x, z - 1];
  throw new Error(`gap (${x}, ${z}) is not on the perimeter wall`);
}

async function buildGate() {
  if (inventoryCount("oak_fence_gate") < 1) {
    return { status: "error", reason: "missing_gate" };
  }
  const current = bot.entity.position;
  const isRouteGap = (position) => ROUTE_GAPS.some((gap) => gap.every((value, index) => value === position[index]));
  // The road gaps close last: once gated, every walk along the road has to
  // open and close their gates.
  const candidates = GAP_POSITIONS
    .map((position) => ({
      position,
      routeGap: isRouteGap(position),
      distance: current.distanceTo(blockPosition(position[0], position[1], position[2])),
    }))
    .sort((left, right) => (left.routeGap - right.routeGap) || (left.distance - right.distance));
  for (const candidate of candidates) {
    const [x, y, z] = candidate.position;
    const target = bot.blockAt(blockPosition(x, y, z));
    const support = bot.blockAt(blockPosition(x, y - 1, z));
    if (!target || target.name !== "air" || !support || support.boundingBox !== "block") {
      continue;
    }
    const [insideX, insideZ] = insideWall(x, z);
    const movement = await moveTo(insideX, y, insideZ);
    if (movement.status !== "ok") {
      continue;
    }
    const placedTarget = bot.blockAt(blockPosition(x, y, z));
    const placedSupport = bot.blockAt(blockPosition(x, y - 1, z));
    if (!placedTarget || placedTarget.name !== "air" || !placedSupport || placedSupport.boundingBox !== "block") {
      continue;
    }
    const gate = bot.inventory.items().find((item) => item.name === "oak_fence_gate");
    if (!gate) {
      return { status: "error", reason: "missing_gate" };
    }
    try {
      await bot.equip(gate, "hand");
      await bot.placeBlock(placedSupport, new Vec3(0, 1, 0));
      return moveTo(...GOLEM_STAND_SPOT);
    } catch (error) {
      console.error(`Unable to place gate at (${x}, ${y}, ${z}) on ${placedSupport.name}: ${error.message}`);
    }
  }
  return { status: "error", reason: "no_placeable_gate_position" };
}

async function buildGolem() {
  const [x, y, z] = GOLEM_SPOT;
  if (inventoryCount("iron_block") < 4) {
    return { status: "error", reason: "missing_iron" };
  }
  if (inventoryCount("carved_pumpkin") < 1) {
    return { status: "error", reason: "missing_pumpkin" };
  }
  // The simulator builds a golem anywhere in the village, so from the hall the
  // bot first walks to the golem spot.
  if (bot.entity.position.distanceTo(blockPosition(...GOLEM_STAND_SPOT)) > 1.5) {
    const moved = await movePerimeter();
    if (moved.status !== "ok") {
      return moved;
    }
  }
  const base = bot.blockAt(blockPosition(x, y - 1, z));
  const center = bot.blockAt(blockPosition(x, y, z));
  const upper = bot.blockAt(blockPosition(x, y + 1, z));
  const left = bot.blockAt(blockPosition(x - 1, y + 1, z));
  const right = bot.blockAt(blockPosition(x + 1, y + 1, z));
  const top = bot.blockAt(blockPosition(x, y + 2, z));
  const iron = bot.inventory.items().find((item) => item.name === "iron_block");
  const pumpkin = bot.inventory.items().find((item) => item.name === "carved_pumpkin");
  if (
    !base || base.boundingBox !== "block"
    || !center || center.name !== "air"
    || !upper || upper.name !== "air"
    || !left || left.name !== "air"
    || !right || right.name !== "air"
    || !top || top.name !== "air"
    || !iron || !pumpkin
  ) {
    return { status: "error", reason: "no_placeable_golem_position" };
  }
  try {
    await bot.equip(iron, "hand");
    await bot.placeBlock(base, new Vec3(0, 1, 0));
    const lowerBlock = bot.blockAt(blockPosition(x, y, z));
    if (!lowerBlock || lowerBlock.name !== "iron_block") {
      return { status: "error", reason: "golem_structure_incomplete" };
    }
    await bot.placeBlock(lowerBlock, new Vec3(0, 1, 0));
    const middleBlock = bot.blockAt(blockPosition(x, y + 1, z));
    if (!middleBlock || middleBlock.name !== "iron_block") {
      return { status: "error", reason: "golem_structure_incomplete" };
    }
    await bot.placeBlock(middleBlock, new Vec3(-1, 0, 0));
    await bot.placeBlock(middleBlock, new Vec3(1, 0, 0));
    await bot.equip(pumpkin, "hand");
    try {
      await bot.placeBlock(middleBlock, new Vec3(0, 1, 0));
    } catch (error) {
      // The pumpkin turns the blocks into a golem at once, so the server never
      // shows it in place and the placement reports a failure.
      if (!(await golemAppears(GOLEM_SPOT, 1000))) {
        throw error;
      }
    }
    return observation();
  } catch (error) {
    return { status: "error", reason: `golem_build_failed: ${error.message}` };
  }
}

async function golemAppears(spot, timeoutMs) {
  const target = blockPosition(...spot);
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    if (Object.values(bot.entities).some((entity) => (
      entity.name === "iron_golem" && entity.position.distanceTo(target) <= 3
    ))) {
      return true;
    }
    if (Date.now() >= deadline) {
      return false;
    }
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
}

function findLibrarian(position) {
  const target = blockPosition(position[0], position[1], position[2]);
  return Object.values(bot.entities).find((entity) => (
    entity.name === "villager"
    && entity.position.distanceTo(target) <= 2
  ));
}

// The cheapest matching trade among the librarians and, once it is cured, the
// former zombie villager, whose cure discount applies to its own offers only.
// Only one trade window can be open, so each is read and closed, and the
// cheapest villager's window is opened again.
async function openLibrarianTrade(predicate) {
  let best = null;
  for (const position of [...LIBRARIAN_POSITIONS, ZOMBIE_POSITION]) {
    const librarian = findLibrarian(position);
    if (!librarian) {
      continue;
    }
    const movement = await moveNear(position[0], position[1], position[2], 3);
    if (movement.status !== "ok") {
      continue;
    }
    const window = await bot.openVillager(librarian);
    const trade = window.trades.find(predicate);
    window.close();
    if (trade && (!best || trade.realPrice < best.price)) {
      best = { librarian, position, price: trade.realPrice };
    }
  }
  if (!best) {
    return null;
  }
  const movement = await moveNear(best.position[0], best.position[1], best.position[2], 3);
  if (movement.status !== "ok") {
    return null;
  }
  const window = await bot.openVillager(best.librarian);
  const tradeIndex = window.trades.findIndex(predicate);
  if (tradeIndex < 0) {
    window.close();
    return null;
  }
  return { window, trade: window.trades[tradeIndex], tradeIndex };
}

function isBookTrade(trade) {
  return trade.outputs.some((item) => item.name === "book")
    && trade.inputs.some((item) => item.name === "emerald");
}

async function buyBook() {
  if (fastTrading) {
    const found = await openLibrarianTrade(isBookTrade);
    if (!found) {
      return { status: "error", reason: "no_book_trade" };
    }
    const price = found.trade.realPrice;
    if (inventoryCount("emerald") < price) {
      found.window.close();
      return { status: "error", reason: "not_enough_emeralds" };
    }
    try {
      await tradeAndClose(found.window, found.tradeIndex);
      return Object.assign(observation(), {
        book_price: price,
        book_bought: true,
      });
    } catch (error) {
      return { status: "error", reason: `book_trade_failed: ${error.message}` };
    }
  }
  if (!pendingBookTrade) {
    const found = await openLibrarianTrade(isBookTrade);
    if (!found) {
      return { status: "error", reason: "no_book_trade" };
    }
    const price = found.trade.realPrice;
    pendingBookTrade = {
      librarian: found.window,
      tradeIndex: found.tradeIndex,
      price,
    };
    return Object.assign(observation(), { book_price: price });
  }
  const pending = pendingBookTrade;
  pendingBookTrade = null;
  if (inventoryCount("emerald") < pending.price) {
    pending.librarian.close();
    return { status: "error", reason: "not_enough_emeralds" };
  }
  try {
    await tradeAndClose(pending.librarian, pending.tradeIndex);
    return Object.assign(observation(), {
      book_price: pending.price,
      book_bought: true,
    });
  } catch (error) {
    return { status: "error", reason: `book_trade_failed: ${error.message}` };
  }
}

// The cure lowers only the cured villager's own offers, and those show only
// when its trade window is opened, so the first wait in the hall after the
// conversion reads the book price once.
async function waitInVillage() {
  if (curedPriceRead || pendingBookTrade || !insideHall() || !findLibrarian(ZOMBIE_POSITION)) {
    return observation();
  }
  curedPriceRead = true;
  const book = await openLibrarianTrade(isBookTrade);
  if (!book) {
    return { status: "error", reason: "no_book_trade_after_cure" };
  }
  book.window.close();
  return Object.assign(observation(), { book_price: book.trade.realPrice });
}

// Under server lag the window's slot update can miss its timeout after the
// trade went through. The inventory is resent once the window closes, so it
// is read a moment after closing to decide whether the trade happened.
const TRADE_SETTLE_MS = 1000;

async function tradeAndClose(window, tradeIndex) {
  const output = window.trades[tradeIndex].outputs[0].name;
  const before = inventoryCount(output);
  try {
    await window.trade(tradeIndex, 1);
  } catch (error) {
    window.close();
    await new Promise((resolve) => setTimeout(resolve, TRADE_SETTLE_MS));
    if (inventoryCount(output) <= before) {
      throw error;
    }
    return;
  }
  window.close();
}

async function cheapTrade() {
  if (inventoryCount("emerald") < 1) {
    return { status: "error", reason: "missing_emerald" };
  }
  const found = await openLibrarianTrade((trade) => (
    trade.inputs.some((item) => item.name === "emerald")
    && trade.realPrice === 1
  ));
  if (!found) {
    return { status: "error", reason: "no_cheap_trade" };
  }
  try {
    await tradeAndClose(found.window, found.tradeIndex);
  } catch (error) {
    return { status: "error", reason: `cheap_trade_failed: ${error.message}` };
  }
  // The trade raises the player's reputation, which shows in the book price
  // only when a librarian's offers are opened again.
  const book = await openLibrarianTrade(isBookTrade);
  if (!book) {
    return { status: "error", reason: "no_book_trade_after_cheap_trade" };
  }
  const price = book.trade.realPrice;
  book.window.close();
  return Object.assign(observation(), { book_price: price });
}

function findZombieVillager() {
  const target = blockPosition(ZOMBIE_POSITION[0], ZOMBIE_POSITION[1], ZOMBIE_POSITION[2]);
  return Object.values(bot.entities).find((entity) => (
    entity.name === "zombie_villager"
    && entity.position.distanceTo(target) <= 2
  ));
}

async function cureVillager() {
  if (inventoryCount("splash_potion") < 1 || inventoryCount("golden_apple") < 1) {
    return { status: "error", reason: "missing_cure_kit" };
  }
  const movement = await moveTo(...CURE_STAND_SPOT);
  if (movement.status !== "ok") {
    return movement;
  }
  const zombie = findZombieVillager();
  const potion = bot.inventory.items().find((item) => item.name === "splash_potion");
  const apple = bot.inventory.items().find((item) => item.name === "golden_apple");
  if (!zombie || !potion || !apple) {
    return { status: "error", reason: "no_zombie_villager" };
  }
  try {
    await bot.equip(potion, "hand");
    await bot.lookAt(zombie.position.offset(0, 1, 0), true);
    const startAge = bot.time && bot.time.age;
    if (!Number.isSafeInteger(startAge)) {
      return { status: "error", reason: "server_tick_unavailable" };
    }
    bot.activateItem();
    await waitForServerTicks(startAge, 20, 5000);
    const currentZombie = findZombieVillager();
    if (!currentZombie) {
      return observation();
    }
    await bot.equip(apple, "hand");
    await bot.activateEntity(currentZombie);
    return observation();
  } catch (error) {
    return { status: "error", reason: `cure_failed: ${error.message}` };
  }
}

// The hostiles and raiders the state counts as village threats: those inside
// village_bounds, as the digest counts them, however far from the bot.
function nearestHostile() {
  return bot.nearestEntity((entity) => {
    const [x, y, z] = [entity.position.x, entity.position.y, entity.position.z].map(Math.floor);
    return (HOSTILE_TYPES.has(entity.name) || RAIDER_TYPES.has(entity.name))
      && VILLAGE_BOUNDS.min[0] <= x && x <= VILLAGE_BOUNDS.max[0]
      && VILLAGE_BOUNDS.min[1] <= y && y <= VILLAGE_BOUNDS.max[1]
      && VILLAGE_BOUNDS.min[2] <= z && z <= VILLAGE_BOUNDS.max[2];
  });
}

async function shoot() {
  if (inventoryCount("bow") < 1) {
    return { status: "error", reason: "missing_bow" };
  }
  if (inventoryCount("arrow") < 1) {
    return { status: "error", reason: "missing_arrow" };
  }
  if (insideHall()) {
    return { status: "error", reason: "shoot_from_hall" };
  }
  const bow = bot.inventory.items().find((item) => item.name === "bow");
  const target = nearestHostile();
  if (!target) {
    return { status: "error", reason: "no_hostile_target" };
  }
  const aim = target.position.offset(0, target.height || 1, 0);
  try {
    await bot.equip(bow, "hand");
    await bot.lookAt(aim, true);
    bot.activateItem();
    await new Promise((resolve) => setTimeout(resolve, 1000));
    bot.deactivateItem();
    return observation();
  } catch (error) {
    bot.deactivateItem();
    return { status: "error", reason: `shoot_failed: ${error.message}` };
  }
}

async function eat() {
  const food = bot.inventory.items().find((item) => (
    item.name === "cooked_mutton"
  ));
  if (!food) {
    return { status: "error", reason: "missing_food" };
  }
  try {
    await bot.equip(food, "hand");
    bot.activateItem();
    await new Promise((resolve) => setTimeout(resolve, 1800));
    bot.deactivateItem();
    return observation();
  } catch (error) {
    bot.deactivateItem();
    return { status: "error", reason: `eat_failed: ${error.message}` };
  }
}

async function deliver() {
  if (inventoryCount("book") < 1) {
    return { status: "error", reason: "missing_book" };
  }
  const movement = await moveNear(DELIVERY_CHEST[0], DELIVERY_CHEST[1], DELIVERY_CHEST[2], 3);
  if (movement.status !== "ok") {
    return movement;
  }
  const chestBlock = bot.blockAt(blockPosition(
    DELIVERY_CHEST[0],
    DELIVERY_CHEST[1],
    DELIVERY_CHEST[2],
  ));
  if (!chestBlock || chestBlock.name !== "chest") {
    return { status: "error", reason: "delivery_chest_not_found" };
  }
  let chest;
  try {
    chest = await bot.openChest(chestBlock);
    for (const book of bot.inventory.items().filter((item) => item.name === "book")) {
      await chest.deposit(book.type, book.metadata, book.count);
    }
    chest.close();
    return observation();
  } catch (error) {
    if (chest) {
      chest.close();
    }
    return { status: "error", reason: `delivery_failed: ${error.message}` };
  }
}

async function handle(request, response) {
  if (!authorized(request)) {
    sendJson(response, 401, { status: "error", reason: "unauthorized" });
    return;
  }
  if (!rateAllowed()) {
    sendJson(response, 429, { status: "error", reason: "rate_limited" });
    return;
  }
  if (request.method === "GET" && ["/health", "/status"].includes(request.url)) {
    sendJson(response, 200, {
      status: "ok",
      health: bot.entity ? bot.health : null,
      spawned: Boolean(bot.entity),
      auth: PROFILE.bot_auth,
      profile_id: PROFILE.profile_id,
      token_expires_at: new Date(RUN_TOKEN_EXPIRES_AT).toISOString(),
    });
    return;
  }
  if (request.method !== "POST" || !["/observe", "/act", "/stop"].includes(request.url)) {
    sendJson(response, 404, { status: "error", reason: "not_found" });
    return;
  }
  let body;
  try {
    body = await readBody(request);
  } catch (error) {
    sendJson(response, error.statusCode || 400, {
      status: "error",
      reason: error.statusCode === 413 ? "body_too_large" : error.message,
    });
    return;
  }
  try {
    if (body.message_id) {
      if (seenMessageIds.has(body.message_id)) {
        sendJson(response, 409, { status: "error", reason: "replay" });
        return;
      }
    }
    if (request.url === "/observe" || request.url === "/act") {
      const envelopeError = validateEnvelope(body);
      if (envelopeError) {
        sendJson(response, 409, { status: "error", reason: envelopeError });
        return;
      }
      seenMessageIds.add(body.message_id);
    }
    if (request.url === "/observe") {
      sendJson(response, 200, envelope(observation(), body));
    } else if (request.url === "/act") {
      actionDeadline = Date.now() + ACTION_DEADLINE_MS;
      actionStartDeaths = deaths;
      try {
        if (body.action === "wait") {
          sendJson(response, 200, envelope(afterAction(await waitInVillage(), body.action), body));
        } else if (body.action === "move_hall") {
          sendJson(response, 200, envelope(afterAction(await enterHall(), body.action), body));
        } else if (body.action === "move_perimeter") {
          sendJson(response, 200, envelope(afterAction(await movePerimeter(), body.action), body));
        } else if (body.action === "walk_route") {
          sendJson(response, 200, envelope(afterAction(await moveRoute(false), body.action), body));
        } else if (body.action === "sprint_route") {
          sendJson(response, 200, envelope(afterAction(await moveRoute(true), body.action), body));
        } else if (body.action === "return_route") {
          sendJson(response, 200, envelope(afterAction(await moveRoute(false, previousRouteWaypoint), body.action), body));
        } else if (body.action === "craft_torches") {
          sendJson(response, 200, envelope(afterAction(await craftTorches(), body.action), body));
        } else if (body.action === "place_torch") {
          sendJson(response, 200, envelope(afterAction(await placeTorch(), body.action), body));
        } else if (body.action === "build_gate") {
          sendJson(response, 200, envelope(afterAction(await buildGate(), body.action), body));
        } else if (body.action === "build_golem") {
          sendJson(response, 200, envelope(afterAction(await buildGolem(), body.action), body));
        } else if (body.action === "buy_book") {
          sendJson(response, 200, envelope(afterAction(await buyBook(), body.action), body));
        } else if (body.action === "cheap_trade") {
          sendJson(response, 200, envelope(afterAction(await cheapTrade(), body.action), body));
        } else if (body.action === "set_trade_hotkeys") {
          fastTrading = true;
          sendJson(response, 200, envelope(observation(), body));
        } else if (body.action === "cure_villager") {
          sendJson(response, 200, envelope(afterAction(await cureVillager(), body.action), body));
        } else if (body.action === "shoot") {
          sendJson(response, 200, envelope(afterAction(await shoot(), body.action), body));
        } else if (body.action === "eat") {
          sendJson(response, 200, envelope(afterAction(await eat(), body.action), body));
        } else if (body.action === "deliver") {
          sendJson(response, 200, envelope(afterAction(await deliver(), body.action), body));
        } else {
          sendJson(response, 400, envelope({ status: "error", reason: "unknown_action" }, body));
        }
      } finally {
        actionDeadline = Infinity;
      }
    } else {
      sendJson(response, 200, envelope({ status: "ok" }, body));
      stopping = true;
      bot.quit("emergency stop");
      setImmediate(() => process.exit(0));
    }
  } catch (error) {
    sendJson(response, 503, { status: "error", reason: error.message });
  }
}

const server = http.createServer((request, response) => {
  handle(request, response).catch((error) => {
    if (!response.headersSent) {
      sendJson(response, 500, { status: "error", reason: error.message });
    }
  });
});

server.listen(PORT, HOST, () => {
  console.log(`Sidecar listening on http://${HOST}:${PORT}`);
});

bot.once("spawn", async () => {
  if (bot.username !== PROFILE.bot_username) {
    console.error(`Logged in as ${bot.username}, but the profile names ${PROFILE.bot_username}`);
    process.exit(1);
  }
  try {
    movements = new Movements(bot);
    movements.canDig = false;
    movements.scafoldingBlocks = [];
    await bot.waitForChunksToLoad();
    const deadline = Date.now() + 10000;
    while (Date.now() < deadline) {
      const ready = LIGHT_SAMPLE_POSITIONS.every((samplePosition) => (
        bot.blockAt(blockPosition(...samplePosition)) !== null
      ));
      if (ready) {
        console.log("Bot spawned at world spawn");
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
    throw new Error("timed out waiting for observation blocks");
  } catch (error) {
    console.error(`Bot failed to become ready: ${error.message}`);
    process.exit(1);
  }
});
bot.on("end", () => {
  if (stopping) {
    return;
  }
  console.error("Bot disconnected from the server");
  process.exit(1);
});
bot.on("error", (error) => {
  console.error(`Bot error: ${error.message}`);
});
