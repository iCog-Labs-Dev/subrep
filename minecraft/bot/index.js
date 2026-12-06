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
    || waypoints.length === 0
    || waypoints.some((position) => (
      !Array.isArray(position)
      || position.length !== 3
      || position.some((coordinate) => !Number.isInteger(coordinate))
    ))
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
  };
}

const AREAS_DATA = loadRouteWaypoints();
const ROUTE_WAYPOINTS = AREAS_DATA.waypoints;
const TORCH_POSITIONS = AREAS_DATA.torchPositions;
const GAP_POSITIONS = AREAS_DATA.gapPositions;
const LIGHT_SAMPLE_POSITIONS = AREAS_DATA.lightSamplePositions;
const GOLEM_SPOT = AREAS_DATA.golemSpot;
const GOLEM_STAND_SPOT = [GOLEM_SPOT[0], GOLEM_SPOT[1], GOLEM_SPOT[2] - 1];
const DELIVERY_CHEST = AREAS_DATA.deliveryChest;
const LIBRARIAN_POSITIONS = AREAS_DATA.librarianPositions;
const ZOMBIE_POSITION = AREAS_DATA.zombiePosition;
const HALL_START = AREAS_DATA.hallStart;
const HOSTILE_TYPES = new Set([
  "zombie", "skeleton", "spider", "creeper", "enderman", "witch", "slime",
  "cave_spider", "drowned", "husk", "stray", "phantom", "blaze", "ghast",
  "magma_cube", "silverfish", "zombie_pigman", "zombified_piglin",
  "piglin_brute", "hoglin", "zoglin",
]);
const RAIDER_TYPES = new Set([
  "pillager", "vindicator", "evoker", "ravager", "illusioner",
]);
const NOT_IMPLEMENTED_ACTIONS = new Set([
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
  return { username: account, auth: "microsoft", profilesFolder: resolvedCache };
}

const bot = mineflayer.createBot({
  host: PROFILE.host,
  port: PROFILE.port,
  version: "1.21.8",
  ...botLogin(),
});
bot.loadPlugin(pathfinder);

let movements;
let stopping = false;
const requestTimes = [];
const seenMessageIds = new Set();
const raidBossBars = new Set();
// Deaths since this bot joined. A respawned bot has full health again, so the
// observation reports deaths and the environment treats any as health 0.
let deaths = 0;
bot.on("death", () => {
  deaths += 1;
});
let pendingBookTrade = null;
let fastTrading = false;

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

// prismarine-chunk 1.41.0 decodes light arrays as big-endian 64-bit longs, but
// the protocol sends them as plain bytes, so each 16-block x row comes back with
// its 8 bytes reversed. The true light of a block therefore sits at a mirrored x
// within the same chunk; the mapping is its own inverse.
function storedLightPosition(x, y, z) {
  const localX = x & 15;
  const storedX = 2 * (7 - (localX >> 1)) + (localX & 1);
  return blockPosition(x - localX + storedX, y, z);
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
  const lightSamples = LIGHT_SAMPLE_POSITIONS.map((samplePosition) => {
    const block = bot.blockAt(storedLightPosition(...samplePosition));
    if (!block || !Number.isInteger(block.light)) {
      throw new Error(
        `Light data is unavailable at (${samplePosition.join(", ")})`,
      );
    }
    return { position: samplePosition, light: block.light };
  });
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

function moveTo(x, y, z) {
  const position = bot.entity.position;
  if (
    Math.floor(position.x) === x
    && Math.floor(position.y) === y
    && Math.floor(position.z) === z
  ) {
    return observation();
  }
  if (!movements) {
    throw new Error("bot is not ready");
  }
  return new Promise((resolve) => {
    const timeout = setTimeout(() => {
      cleanup();
      resolve({ status: "error", reason: "movement_timeout" });
    }, 30000);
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
      bot.removeListener("goal_reached", onGoalReached);
      bot.removeListener("path_update", onPathUpdate);
      bot.pathfinder.stop();
    }
    bot.once("goal_reached", onGoalReached);
    bot.on("path_update", onPathUpdate);
    bot.pathfinder.setMovements(movements);
    bot.pathfinder.setGoal(new goals.GoalBlock(x, y, z));
  });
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

async function moveRoute(sprint, chooseWaypoint = nextRouteWaypoint) {
  const waypoint = chooseWaypoint();
  if (!waypoint) {
    return observation();
  }
  const age = bot.time && bot.time.age;
  if (!Number.isSafeInteger(age)) {
    return { status: "error", reason: "server_tick_unavailable" };
  }
  const position = bot.entity.position;
  await bot.lookAt(new Vec3(waypoint[0], position.y, waypoint[2]), true);
  const startAge = bot.time.age;
  bot.setControlState("forward", true);
  bot.setControlState("sprint", sprint);
  try {
    await waitForServerTicks(startAge, 100, 30000);
    return observation();
  } catch (error) {
    return { status: "error", reason: `route_tick_wait_failed: ${error.message}` };
  } finally {
    bot.setControlState("forward", false);
    bot.setControlState("sprint", false);
  }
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
  if (!movements) {
    throw new Error("bot is not ready");
  }
  return new Promise((resolve) => {
    const timeout = setTimeout(() => {
      cleanup();
      resolve({ status: "error", reason: "movement_timeout" });
    }, 30000);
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
      bot.removeListener("goal_reached", onGoalReached);
      bot.removeListener("path_update", onPathUpdate);
      bot.pathfinder.stop();
    }
    bot.once("goal_reached", onGoalReached);
    bot.on("path_update", onPathUpdate);
    bot.pathfinder.setMovements(movements);
    bot.pathfinder.setGoal(new goals.GoalNear(x, y, z, radius));
  });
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

async function buildGate() {
  if (inventoryCount("oak_fence_gate") < 1) {
    return { status: "error", reason: "missing_gate" };
  }
  const current = bot.entity.position;
  const candidates = GAP_POSITIONS
    .map((position) => ({
      position,
      distance: current.distanceTo(blockPosition(position[0], position[1], position[2])),
    }))
    .sort((left, right) => left.distance - right.distance);
  for (const candidate of candidates) {
    const [x, y, z] = candidate.position;
    const target = bot.blockAt(blockPosition(x, y, z));
    const support = bot.blockAt(blockPosition(x, y - 1, z));
    if (!target || target.name !== "air" || !support || support.boundingBox !== "block") {
      continue;
    }
    const movement = await moveNear(x, y, z, 3);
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
      return observation();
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
  if (
    bot.entity.position.distanceTo(
      blockPosition(...GOLEM_STAND_SPOT),
    ) > 1.5
  ) {
    return { status: "error", reason: "must_move_to_perimeter" };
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
    await bot.placeBlock(middleBlock, new Vec3(0, 1, 0));
    return observation();
  } catch (error) {
    return { status: "error", reason: `golem_build_failed: ${error.message}` };
  }
}

function findLibrarian(position) {
  const target = blockPosition(position[0], position[1], position[2]);
  return Object.values(bot.entities).find((entity) => (
    entity.name === "villager"
    && entity.position.distanceTo(target) <= 2
  ));
}

async function openLibrarianTrade(predicate) {
  for (const position of LIBRARIAN_POSITIONS) {
    const librarian = findLibrarian(position);
    if (!librarian) {
      continue;
    }
    const movement = await moveNear(position[0], position[1], position[2], 3);
    if (movement.status !== "ok") {
      continue;
    }
    const window = await bot.openVillager(librarian);
    const tradeIndex = window.trades.findIndex(predicate);
    if (tradeIndex >= 0) {
      return { window, trade: window.trades[tradeIndex], tradeIndex };
    }
    window.close();
  }
  return null;
}

async function buyBook() {
  if (fastTrading) {
    const found = await openLibrarianTrade((trade) => (
      trade.outputs.some((item) => item.name === "book")
      && trade.inputs.some((item) => item.name === "emerald")
    ));
    if (!found) {
      return { status: "error", reason: "no_book_trade" };
    }
    const price = found.trade.realPrice;
    if (inventoryCount("emerald") < price) {
      found.window.close();
      return { status: "error", reason: "not_enough_emeralds" };
    }
    try {
      await found.window.trade(found.tradeIndex, 1);
      found.window.close();
      return Object.assign(observation(), {
        book_price: price,
        book_bought: true,
      });
    } catch (error) {
      found.window.close();
      return { status: "error", reason: `book_trade_failed: ${error.message}` };
    }
  }
  if (!pendingBookTrade) {
    const found = await openLibrarianTrade((trade) => (
      trade.outputs.some((item) => item.name === "book")
      && trade.inputs.some((item) => item.name === "emerald")
    ));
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
    await pending.librarian.trade(pending.tradeIndex, 1);
    pending.librarian.close();
    return Object.assign(observation(), {
      book_price: pending.price,
      book_bought: true,
    });
  } catch (error) {
    pending.librarian.close();
    return { status: "error", reason: `book_trade_failed: ${error.message}` };
  }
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
    await found.window.trade(found.tradeIndex, 1);
    found.window.close();
    return observation();
  } catch (error) {
    found.window.close();
    return { status: "error", reason: `cheap_trade_failed: ${error.message}` };
  }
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
  const movement = await moveNear(ZOMBIE_POSITION[0], ZOMBIE_POSITION[1], ZOMBIE_POSITION[2], 3);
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

function nearestHostile() {
  return bot.nearestEntity((entity) => (
    (HOSTILE_TYPES.has(entity.name) || RAIDER_TYPES.has(entity.name))
    && bot.entity.position.distanceTo(entity.position) <= 30
  ));
}

async function shoot() {
  if (inventoryCount("bow") < 1) {
    return { status: "error", reason: "missing_bow" };
  }
  if (inventoryCount("arrow") < 1) {
    return { status: "error", reason: "missing_arrow" };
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
      if (NOT_IMPLEMENTED_ACTIONS.has(body.action)) {
        sendJson(response, 200, envelope({
          status: "not_implemented",
          action: body.action,
        }, body));
      } else if (body.action === "wait") {
        sendJson(response, 200, envelope(observation(), body));
      } else if (body.action === "move_hall") {
        sendJson(response, 200, envelope(await moveTo(...HALL_START), body));
      } else if (body.action === "move_perimeter") {
        sendJson(response, 200, envelope(await moveTo(...GOLEM_STAND_SPOT), body));
      } else if (body.action === "walk_route") {
        sendJson(response, 200, envelope(await moveRoute(false), body));
      } else if (body.action === "sprint_route") {
        sendJson(response, 200, envelope(await moveRoute(true), body));
      } else if (body.action === "return_route") {
        sendJson(response, 200, envelope(await moveRoute(false, previousRouteWaypoint), body));
      } else if (body.action === "craft_torches") {
        sendJson(response, 200, envelope(await craftTorches(), body));
      } else if (body.action === "place_torch") {
        sendJson(response, 200, envelope(await placeTorch(), body));
      } else if (body.action === "build_gate") {
        sendJson(response, 200, envelope(await buildGate(), body));
      } else if (body.action === "build_golem") {
        sendJson(response, 200, envelope(await buildGolem(), body));
      } else if (body.action === "buy_book") {
        sendJson(response, 200, envelope(await buyBook(), body));
      } else if (body.action === "cheap_trade") {
        sendJson(response, 200, envelope(await cheapTrade(), body));
      } else if (body.action === "set_trade_hotkeys") {
        fastTrading = true;
        sendJson(response, 200, envelope(observation(), body));
      } else if (body.action === "cure_villager") {
        sendJson(response, 200, envelope(await cureVillager(), body));
      } else if (body.action === "shoot") {
        sendJson(response, 200, envelope(await shoot(), body));
      } else if (body.action === "eat") {
        sendJson(response, 200, envelope(await eat(), body));
      } else if (body.action === "deliver") {
        sendJson(response, 200, envelope(await deliver(), body));
      } else {
        sendJson(response, 400, envelope({ status: "error", reason: "unknown_action" }, body));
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
