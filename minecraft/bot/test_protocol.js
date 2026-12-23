const assert = require("assert");
const fs = require("fs");
const http = require("http");
const os = require("os");
const path = require("path");
const { spawn } = require("child_process");

function request(method, url, token, body) {
  return new Promise((resolve, reject) => {
    const parsed = new URL(url);
    const payload = body === undefined ? "" : JSON.stringify(body);
    const request = http.request({
      hostname: parsed.hostname,
      port: parsed.port,
      path: parsed.pathname,
      method,
      headers: {
        "X-SubRep-Token": token,
        "Content-Type": "application/json",
        "Content-Length": Buffer.byteLength(payload),
      },
    }, (response) => {
      let data = "";
      response.on("data", (chunk) => { data += chunk; });
      response.on("end", () => resolve({
        statusCode: response.statusCode,
        body: data ? JSON.parse(data) : null,
      }));
    });
    request.on("error", reject);
    request.end(payload);
  });
}

async function main() {
  const mockDir = fs.mkdtempSync(path.join(os.tmpdir(), "subrep-bot-mock-"));
  const areas = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "world", "areas.json"), "utf8"));
  const librarianAt = areas.protected_villagers[0].position.join(", ");
  const [doorX, doorY, doorZ] = areas.hall.door;
  // A closed gate in the road's west wall gap, as after build_gate has closed it.
  const roadZ = areas.route.waypoints[0][2];
  const [gateX, gateY, gateZ] = areas.perimeter.gap_positions
    .filter((position) => position[2] === roadZ)
    .sort((left, right) => left[0] - right[0])[0];
  const [standX, standY, standZ] = [areas.golem_spot[0], areas.golem_spot[1], areas.golem_spot[2] - 1];
  const [sample0, sample1] = areas.light_sample_positions.map((position) => position.join(", "));
  // Written by the test to make the next trade's slot update time out, after
  // the book arrived ("arrived") or with nothing traded ("lost").
  const slotTimeoutPath = path.join(mockDir, "slot-timeout");
  const doorwayBlocksPath = path.join(mockDir, "doorway-blocks");
  // Written by the test to hold the bot in the block it names ("x,y,z"), as a
  // bot wedged in a door frame, or to stop the pathfinder from moving at all.
  const doorwayTrapPath = path.join(mockDir, "doorway-trap");
  const pathStallsPath = path.join(mockDir, "path-stalls");
  // Written by the test to knock the bot that many blocks sideways (along z)
  // each time it starts through an opening, as a zombie's hit does, or to put
  // the bot at "x,y,z" before the next action.
  const knockbackPath = path.join(mockDir, "knockback");
  const placeBotPath = path.join(mockDir, "place-bot");
  // Written by the test to put mobs in the world, one "name,x,y,z" per line, or
  // to kill the bot the next time it walks forward, as a mob does at a door.
  const mobsPath = path.join(mockDir, "mobs");
  const diePath = path.join(mockDir, "die");
  const [settleX, settleY, settleZ] = areas.settlement.door;
  fs.mkdirSync(path.join(mockDir, "mineflayer-pathfinder"), { recursive: true });
  fs.writeFileSync(path.join(mockDir, "mineflayer.js"), `
    const EventEmitter = require("events");
    const bot = new EventEmitter();
    const position = (x, y, z) => ({
      x,
      y,
      z,
      distanceTo(other) {
        return Math.hypot(this.x - other.x, this.y - other.y, this.z - other.z);
      },
      offset(dx, dy, dz) {
        return position(this.x + dx, this.y + dy, this.z + dz);
      },
    });
    bot._client = new EventEmitter();
    bot.username = "protocol_bot";
    let botPosition = position(${librarianAt});
    bot.entity = {
      get position() {
        const fs = require("fs");
        if (fs.existsSync(${JSON.stringify(placeBotPath)})) {
          const [x, y, z] = fs.readFileSync(${JSON.stringify(placeBotPath)}, "utf8").split(",").map(Number);
          fs.rmSync(${JSON.stringify(placeBotPath)});
          botPosition = position(x, y, z);
        }
        return botPosition;
      },
      set position(value) { botPosition = value; },
      attributes: {
        "generic.armor": {
          value: 0,
          modifiers: [
            { uuid: "minecraft:armor.boots", amount: 2, operation: 0 },
            { uuid: "minecraft:armor.helmet", amount: 2, operation: 0 },
          ],
        },
      },
      effects: {},
    };
    bot.health = 20;
    bot.food = 20;
    bot.time = { age: 12000 };
    // A flat world: stone below y = 64 and air above, with a torch beside the
    // first light sample and a torch two blocks from the second behind stone.
    const [s0x, s0y, s0z] = [${sample0}];
    const [s1x, s1y, s1z] = [${sample1}];
    const AIR = 0;
    const TORCH = 1;
    const STONE = 2;
    bot.registry = {
      effects: {},
      blocksByStateId: {
        [AIR]: { emitLight: 0, filterLight: 0 },
        [TORCH]: { emitLight: 14, filterLight: 0 },
        [STONE]: { emitLight: 0, filterLight: 15 },
      },
    };
    bot.world = {
      getBlockStateId(point) {
        if (point.y < 64) return STONE;
        if (point.x === s0x && point.y === s0y && point.z === s0z + 1) return TORCH;
        if (point.x === s1x + 2 && point.y === s1y && point.z === s1z) return TORCH;
        if (point.x === s1x + 1 && point.y === s1y && point.z === s1z) return STONE;
        return AIR;
      },
    };
    const items = [
      { name: "emerald", count: 20 },
      { name: "bow", count: 1 },
      { name: "arrow", count: 8 },
      { name: "iron_block", count: 4 },
      { name: "carved_pumpkin", count: 1 },
    ];
    bot.inventory = { items: () => items };
    const librarian = {
      name: "villager",
      position: position(${librarianAt}),
    };
    const entities = { librarian };
    Object.defineProperty(bot, "entities", {
      get() {
        const fs = require("fs");
        for (const key of Object.keys(entities).filter((name) => name.startsWith("mob"))) {
          delete entities[key];
        }
        if (fs.existsSync(${JSON.stringify(mobsPath)})) {
          fs.readFileSync(${JSON.stringify(mobsPath)}, "utf8").trim().split("\\n").forEach((line, index) => {
            const [name, x, y, z] = line.split(",");
            entities[\`mob\${index}\`] = { name, position: position(Number(x), Number(y), Number(z)) };
          });
        }
        return entities;
      },
    });
    // A cheap trade raises reputation, so a reopened window shows a lower book price.
    let bookPrice = 5;
    bot.openVillager = async () => {
      const window = {
        trades: [{
          outputs: [{ name: "book" }],
          inputs: [{ name: "emerald" }],
          realPrice: bookPrice,
        }, {
          outputs: [{ name: "lantern" }],
          inputs: [{ name: "emerald" }],
          realPrice: 1,
        }],
        async trade(index) {
          const slot = require("fs").existsSync(${JSON.stringify(slotTimeoutPath)})
            ? require("fs").readFileSync(${JSON.stringify(slotTimeoutPath)}, "utf8") : "";
          const timeout = new Error("Event updateSlot:2 did not fire within timeout of 20000ms");
          if (slot === "lost") throw timeout;
          const emerald = items.find((item) => item.name === "emerald");
          if (index === 1) {
            emerald.count -= 1;
            bookPrice -= 1;
            return;
          }
          emerald.count -= window.trades[0].realPrice;
          const book = items.find((item) => item.name === "book");
          if (book) book.count += 1;
          else items.push({ name: "book", count: 1 });
          if (slot === "arrived") throw timeout;
        },
        close() { console.log("mock window closed"); },
      };
      return window;
    };
    let hallDoorOpen = false;
    let roadGateOpen = false;
    let settlementDoorOpen = false;
    // Blocks the bot placed; a carved pumpkin on iron turns them into a golem
    // at once, and the server then reports the pumpkin as not placed.
    const placed = new Map();
    let held = null;
    bot.blockAt = (point) => {
      if (point.x === ${doorX} && point.y === ${doorY} && point.z === ${doorZ}) {
        return { name: "oak_door", getProperties: () => ({ open: hallDoorOpen }) };
      }
      if (point.x === ${gateX} && point.y === ${gateY} && point.z === ${gateZ}) {
        return { name: "oak_fence_gate", getProperties: () => ({ open: roadGateOpen }) };
      }
      if (point.x === ${settleX} && point.y === ${settleY} && point.z === ${settleZ}) {
        return { name: "spruce_door", getProperties: () => ({ open: settlementDoorOpen }) };
      }
      const key = \`\${point.x},\${point.y},\${point.z}\`;
      if (placed.has(key)) return { ...placed.get(key), position: point };
      return point.y < 64
        ? { name: "stone", boundingBox: "block", position: point }
        : { name: "air", boundingBox: "empty", position: point };
    };
    bot.equip = async (item) => { held = item.name; };
    bot.placeBlock = async (reference, face) => {
      const target = reference.position.plus(face);
      items.find((item) => item.name === held).count -= 1;
      if (held === "carved_pumpkin") {
        placed.clear();
        bot.entities.golem = { name: "iron_golem", position: position(target.x + 0.5, target.y - 2, target.z + 0.5) };
        throw new Error("Server refused to place carved_pumpkin: the block is still air");
      }
      placed.set(\`\${target.x},\${target.y},\${target.z}\`, { name: held, boundingBox: "block" });
    };
    bot.activateBlock = async (block) => {
      if (block.name === "oak_door") {
        hallDoorOpen = !hallDoorOpen;
        console.log(\`mock hall door open=\${hallDoorOpen}\`);
      }
      if (block.name === "oak_fence_gate") {
        roadGateOpen = !roadGateOpen;
        console.log(\`mock road gate open=\${roadGateOpen}\`);
      }
      if (block.name === "spruce_door") {
        settlementDoorOpen = !settlementDoorOpen;
        console.log(\`mock settlement door open=\${settlementDoorOpen}\`);
      }
    };
    // The mock pathfinder arrives at its goal at once, unless a path-stalls file
    // makes it stand still without ever reaching it.
    bot.pathfinder = {
      setMovements() {},
      setGoal(goal) {
        console.log(\`mock path goal \${goal.x},\${goal.y},\${goal.z}\`);
        if (require("fs").existsSync(${JSON.stringify(pathStallsPath)})) return;
        bot.entity.position = position(goal.x + 0.5, goal.y, goal.z + 0.5);
        setImmediate(() => bot.emit("goal_reached"));
      },
      stop() {},
    };
    bot.waitForChunksToLoad = async () => {};
    // Walking forward lets 100 server ticks pass; the mock bot also arrives at
    // once when it looks at a target up to 3 blocks away, as when it steps
    // through a door or gate, and stays put on longer walks.
    let lookTarget = null;
    let forwardHeld = false;
    const near = (point) => Math.hypot(point.x - bot.entity.position.x, point.z - bot.entity.position.z) <= 3;
    // Knocked off line, the bot gets through only by aiming at the opening again
    // while it walks.
    bot.lookAt = async (point) => {
      lookTarget = point;
      if (forwardHeld && require("fs").existsSync(${JSON.stringify(knockbackPath)}) && near(point)) {
        bot.entity.position = position(point.x, bot.entity.position.y, point.z);
        setImmediate(() => bot.emit("physicsTick"));
      }
    };
    bot.nearestEntity = () => null;
    bot.setControlState = (control, enabled) => {
      if (control === "forward") forwardHeld = enabled;
      if (control === "forward" && enabled && require("fs").existsSync(${JSON.stringify(diePath)})) {
        // Killed where it stands, the bot respawns far from the village.
        require("fs").rmSync(${JSON.stringify(diePath)});
        bot.emit("death");
        bot.entity.position = position(-100.5, 64, -100.5);
      }
      if (control === "forward" && enabled) {
        const here = bot.entity.position;
        // A doorway-blocks count holds the bot in that many doorways, as a mob
        // pushing it off line does on the server.
        const fs = require("fs");
        const blocks = fs.existsSync(${JSON.stringify(doorwayBlocksPath)})
          ? Number(fs.readFileSync(${JSON.stringify(doorwayBlocksPath)}, "utf8")) : 0;
        if (fs.existsSync(${JSON.stringify(knockbackPath)}) && lookTarget && near(lookTarget)) {
          const shift = Number(fs.readFileSync(${JSON.stringify(knockbackPath)}, "utf8"));
          bot.entity.position = position(here.x, here.y, here.z + shift);
          setImmediate(() => bot.emit("physicsTick"));
        } else if (fs.existsSync(${JSON.stringify(doorwayTrapPath)})) {
          const [trapX, trapY, trapZ] = fs.readFileSync(${JSON.stringify(doorwayTrapPath)}, "utf8").split(",").map(Number);
          bot.entity.position = position(trapX + 0.5, trapY, trapZ + 0.5);
          setImmediate(() => bot.emit("physicsTick"));
        } else if (lookTarget && Math.hypot(lookTarget.x - here.x, lookTarget.z - here.z) <= 3) {
          if (blocks > 0) {
            fs.writeFileSync(${JSON.stringify(doorwayBlocksPath)}, String(blocks - 1));
          } else {
            bot.entity.position = position(lookTarget.x, here.y, lookTarget.z);
            setImmediate(() => bot.emit("physicsTick"));
          }
        }
        bot.time.age += 100;
        bot.emit("time");
      }
    };
    bot.loadPlugin = () => {};
    bot.quit = () => bot.emit("end");
    exports.createBot = (options) => {
      console.log(\`mock login username=\${options.username} auth=\${options.auth}\`);
      if (process.env.MOCK_MSA_CODE) {
        options.onMsaCode({ message: "mock device code" });
      }
      setImmediate(() => bot.emit("spawn"));
      return bot;
    };
  `);
  fs.writeFileSync(path.join(mockDir, "mineflayer-pathfinder", "index.js"), `
    exports.pathfinder = () => {};
    exports.Movements = function() {};
    exports.goals = {
      GoalBlock: function(x, y, z) { this.x = x; this.y = y; this.z = z; },
      GoalNear: function(x, y, z) { this.x = x; this.y = y; this.z = z; },
    };
  `);
  fs.writeFileSync(path.join(mockDir, "preload.js"), `
    const Module = require("module");
    const original = Module._load;
    Module._load = function(request, parent, isMain) {
      if (request === "mineflayer") return require(${JSON.stringify(path.join(mockDir, "mineflayer.js"))});
      if (request === "mineflayer-pathfinder") return require(${JSON.stringify(path.join(mockDir, "mineflayer-pathfinder", "index.js"))});
      // MOCK_VIEWER=1 stands in for prismarine-viewer; "missing" makes it absent, as on a fresh checkout.
      if (request === "prismarine-viewer" && process.env.MOCK_VIEWER === "missing") {
        const error = new Error("Cannot find module 'prismarine-viewer'");
        error.code = "MODULE_NOT_FOUND";
        throw error;
      }
      if (request === "prismarine-viewer" && process.env.MOCK_VIEWER === "1") {
        return { mineflayer: (_bot, options) => console.log("mock viewer port=" + options.port) };
      }
      return original.apply(this, arguments);
    };
  `);
  const profilePath = path.join(mockDir, "profile.json");
  fs.writeFileSync(profilePath, JSON.stringify({
    profile_id: "protocol_test",
    host: "127.0.0.1",
    port: 25565,
    online_mode: false,
    bot_auth: "offline",
    bot_username: "protocol_bot",
  }));
  const token = "protocol-test-token";
  const child = spawn(process.execPath, ["index.js"], {
    cwd: __dirname,
    env: {
      ...process.env,
      NODE_PATH: mockDir,
      NODE_OPTIONS: `--require ${path.join(mockDir, "preload.js")}`,
      SUBREP_BOT_TOKEN: token,
      SUBREP_SERVER_PROFILE: profilePath,
    },
    stdio: ["ignore", "pipe", "pipe"],
  });
  let childOutput = "";
  child.stdout.on("data", (data) => { childOutput += data.toString(); });
  const doorStates = async () => {
    await new Promise((resolve) => setTimeout(resolve, 100));
    return [...childOutput.matchAll(/mock hall door open=(true|false)/g)].map((match) => match[1]);
  };
  const gateStates = () => [...childOutput.matchAll(/mock road gate open=(true|false)/g)].map((match) => match[1]);
  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("bot did not start")), 5000);
      let output = "";
      child.stdout.on("data", (data) => {
        output += data.toString();
        if (output.includes("Bot spawned at world spawn")) {
          clearTimeout(timer);
          resolve();
        }
      });
      child.on("exit", (code) => reject(new Error(`bot exited: ${code}`)));
    });
    const base = "http://127.0.0.1:25566";
    const health = await request("GET", `${base}/health`, token);
    assert.strictEqual(health.statusCode, 200);
    assert.strictEqual(health.body.auth, "offline");
    const oversized = await request("POST", `${base}/act`, token, {
      action: "wait",
      padding: "x".repeat(1024 * 1024),
    });
    assert.strictEqual(oversized.statusCode, 413);
    await Promise.all(Array.from({ length: 10 }, (_, index) =>
      request("POST", `${base}/observe`, token, {
        message_id: `protocol-observe-${index + 1}`,
        snapshot_id: "dusk_v1",
        world_tick: 12000,
      })));
    const limited = await request("POST", `${base}/observe`, token, {});
    assert.strictEqual(limited.statusCode, 429);
    await new Promise((resolve) => setTimeout(resolve, 1100));
    const first = await request("POST", `${base}/act`, token, {
      action: "buy_book",
      message_id: "protocol-act-11",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(first.statusCode, 200);
    assert.strictEqual(first.body.book_price, 5);
    assert.strictEqual(first.body.armor, 4);
    // Light is computed from the blocks: 14 - 1 beside a torch, 14 - 4 around
    // the stone in front of the second torch, and dark at the others.
    assert.deepStrictEqual(
      first.body.light_samples.map((sample) => sample.light),
      [13, 10, 0, 0, 0, 0, 0, 0, 0, 0],
    );
    assert.strictEqual(first.body.book_bought, undefined);
    assert.strictEqual(first.body.pending_book_trade, true);
    assert.strictEqual(first.body.inventory.find((item) => item.id === "book"), undefined);

    const second = await request("POST", `${base}/act`, token, {
      action: "buy_book",
      message_id: "protocol-act-12",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(second.statusCode, 200);
    assert.strictEqual(second.body.book_bought, true);
    assert.strictEqual(second.body.pending_book_trade, false);
    assert.strictEqual(second.body.inventory.find((item) => item.id === "book").count, 1);
    assert.strictEqual(second.body.inventory.find((item) => item.id === "emerald").count, 15);

    const replay = await request("POST", `${base}/act`, token, {
      action: "wait",
      message_id: "protocol-act-12",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(replay.statusCode, 409);

    const outOfOrder = await request("POST", `${base}/act`, token, {
      action: "wait",
      message_id: "protocol-act-10",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(outOfOrder.body.reason, "out_of_order_message");
    const stale = await request("POST", `${base}/act`, token, {
      action: "wait",
      message_id: "protocol-act-13",
      snapshot_id: "dusk_v1",
      world_tick: 11999,
    });
    assert.strictEqual(stale.body.reason, "stale_world_tick");
    const wrongSnapshot = await request("POST", `${base}/act`, token, {
      action: "wait",
      message_id: "protocol-act-13",
      snapshot_id: "other_snapshot",
      world_tick: 12000,
    });
    assert.strictEqual(wrongSnapshot.body.reason, "wrong_snapshot");

    const fast = await request("POST", `${base}/act`, token, {
      action: "set_trade_hotkeys",
      message_id: "protocol-act-13",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(fast.body.fast_trading, true);
    const fastBook = await request("POST", `${base}/act`, token, {
      action: "buy_book",
      message_id: "protocol-act-14",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(fastBook.body.book_bought, true);
    assert.strictEqual(fastBook.body.inventory.find((item) => item.id === "book").count, 2);

    const route = await request("POST", `${base}/act`, token, {
      action: "walk_route",
      message_id: "protocol-act-15",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(route.statusCode, 200);
    assert.strictEqual(route.body.status, "ok");
    // Leaving the hall opens its door and closes it behind the bot.
    assert.deepStrictEqual(await doorStates(), ["true", "false"]);

    await new Promise((resolve) => setTimeout(resolve, 1100));
    const cure = await request("POST", `${base}/act`, token, {
      action: "cure_villager",
      message_id: "protocol-act-16",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(cure.body.reason, "missing_cure_kit");
    const golem = await request("POST", `${base}/act`, token, {
      action: "build_golem",
      message_id: "protocol-act-17",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    // From the road the bot walks to the golem spot itself, through the closed
    // road gate, which it closes behind it, and builds the golem.
    assert.strictEqual(golem.body.status, "ok");
    assert.strictEqual(golem.body.inventory.find((item) => item.id === "iron_block").count, 0);
    assert.strictEqual(golem.body.inventory.find((item) => item.id === "carved_pumpkin").count, 0);
    assert.deepStrictEqual(gateStates(), ["true", "false"]);
    const shoot = await request("POST", `${base}/act`, token, {
      action: "shoot",
      message_id: "protocol-act-18",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(shoot.body.reason, "no_hostile_target");
    const goHome = await request("POST", `${base}/act`, token, {
      action: "return_route",
      message_id: "protocol-act-19",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(goHome.statusCode, 200);
    assert.strictEqual(goHome.body.status, "ok");
    // The mock bot does not move while walking, so it is still at the golem spot.
    assert.deepStrictEqual(goHome.body.position, [standX, standY, standZ]);
    const inside = await request("POST", `${base}/act`, token, {
      action: "move_hall",
      message_id: "protocol-act-20",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(inside.body.status, "ok");
    // Back through the road gate and the hall door, closing both behind it.
    assert.deepStrictEqual(gateStates(), ["true", "false", "true", "false"]);
    assert.deepStrictEqual(await doorStates(), ["true", "false", "true", "false"]);
    const outside = await request("POST", `${base}/act`, token, {
      action: "move_perimeter",
      message_id: "protocol-act-21",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(outside.body.status, "ok");
    assert.deepStrictEqual(outside.body.position, [standX, standY, standZ]);
    assert.deepStrictEqual(gateStates(), ["true", "false", "true", "false", "true", "false"]);
    assert.deepStrictEqual(await doorStates(), ["true", "false", "true", "false", "true", "false"]);
    const backInside = await request("POST", `${base}/act`, token, {
      action: "move_hall",
      message_id: "protocol-act-22",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(backInside.body.status, "ok");
    const cheap = await request("POST", `${base}/act`, token, {
      action: "cheap_trade",
      message_id: "protocol-act-23",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(cheap.statusCode, 200);
    assert.strictEqual(cheap.body.book_price, 4);
    assert.strictEqual(cheap.body.inventory.find((item) => item.id === "emerald").count, 9);
    const closes = () => [...childOutput.matchAll(/mock window closed/g)].length;
    await new Promise((resolve) => setTimeout(resolve, 1100));
    // A slot update that times out after the book arrived still counts as a
    // trade; each villager window is closed once (read, then trade).
    fs.writeFileSync(slotTimeoutPath, "arrived");
    let before = closes();
    const slow = await request("POST", `${base}/act`, token, {
      action: "buy_book",
      message_id: "protocol-act-24",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(slow.body.book_bought, true);
    assert.strictEqual(slow.body.inventory.find((item) => item.id === "book").count, 3);
    assert.strictEqual(closes() - before, 2);
    // One that times out with nothing traded is refused, again closing once.
    fs.writeFileSync(slotTimeoutPath, "lost");
    before = closes();
    const lost = await request("POST", `${base}/act`, token, {
      action: "buy_book",
      message_id: "protocol-act-25",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.match(lost.body.reason, /^book_trade_failed: Event updateSlot:2/);
    assert.strictEqual(closes() - before, 2);
    fs.rmSync(slotTimeoutPath);
    // Held once in the hall doorway, the bot tries again and gets through.
    fs.writeFileSync(doorwayBlocksPath, "1");
    const pushed = await request("POST", `${base}/act`, token, {
      action: "move_perimeter",
      message_id: "protocol-act-26",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(pushed.body.status, "ok");
    assert.deepStrictEqual((await doorStates()).slice(-2), ["true", "false"]);
    assert.deepStrictEqual(gateStates().slice(-2), ["true", "false"]);
    // Held twice in the road gate, the bot backs out, lines up again and gets
    // through on a later attempt, shutting the gate behind it.
    fs.writeFileSync(doorwayBlocksPath, "2");
    const retried = await request("POST", `${base}/act`, token, {
      action: "move_hall",
      message_id: "protocol-act-27",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(retried.body.status, "ok");
    assert.deepStrictEqual(gateStates().slice(-2), ["true", "false"]);
    assert.deepStrictEqual((await doorStates()).slice(-2), ["true", "false"]);
    // Held in the hall doorway on every attempt, the step is refused after
    // three, naming the door and the mobs near the bot, nearest first and
    // none farther than 6 blocks, and the door is shut again so no mob follows.
    fs.writeFileSync(doorwayBlocksPath, "9");
    const at = (x, y, z) => [x, y, z].map((value) => value.toFixed(1)).join(",");
    fs.writeFileSync(mobsPath, [
      `skeleton,${doorX - 3.5},${doorY},${doorZ + 0.5}`,
      `zombie,${doorX + 20.5},${doorY},${doorZ + 0.5}`,
      `zombie,${doorX + 0.5},${doorY},${doorZ + 0.5}`,
    ].join("\n"));
    const blocked = await request("POST", `${base}/act`, token, {
      action: "move_perimeter",
      message_id: "protocol-act-28",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.match(blocked.body.reason,
      new RegExp(`^doorway_blocked: ${doorX},${doorY},${doorZ} after 3 attempts at [-\\d.,]+ \\(walk_through_stalled\\); mobs near: `));
    assert.strictEqual(blocked.body.reason.split("; mobs near: ")[1],
      `zombie ${at(doorX + 0.5, doorY, doorZ + 0.5)} (1.0), skeleton ${at(doorX - 3.5, doorY, doorZ + 0.5)} (3.0)`);
    assert.deepStrictEqual((await doorStates()).slice(-2), ["true", "false"]);
    fs.rmSync(doorwayBlocksPath);
    fs.rmSync(mobsPath);
    // Wedged in the door frame, the bot is not shut in: the door stays open
    // and the refusal says so.
    fs.writeFileSync(doorwayTrapPath, `${doorX},${doorY},${doorZ}`);
    const trapped = await request("POST", `${base}/act`, token, {
      action: "move_perimeter",
      message_id: "protocol-act-29",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.match(trapped.body.reason, /^doorway_blocked: .* after 3 attempts at .*, left open \(.*\); mobs near: none$/);
    assert.strictEqual((await doorStates()).slice(-1)[0], "true");
    fs.rmSync(doorwayTrapPath);
    // A pathfinder that never moves is given up on as stalled, long before the
    // action's deadline and the sidecar client's 35 s timeout.
    fs.writeFileSync(pathStallsPath, "1");
    const started = Date.now();
    const stalled = await request("POST", `${base}/act`, token, {
      action: "move_hall",
      message_id: "protocol-act-30",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(stalled.body.reason, "movement_stalled");
    assert.ok(Date.now() - started < 15000, `stall took ${Date.now() - started} ms`);
    fs.rmSync(pathStallsPath);
    // Knocked sideways in the hall doorway on every attempt, the bot aims at the
    // doorway again as it walks, gets through and shuts the door behind it.
    const settlementStates = () => [...childOutput.matchAll(/mock settlement door open=(true|false)/g)].map((match) => match[1]);
    fs.writeFileSync(placeBotPath, areas.hall.player_start.join(","));
    fs.writeFileSync(knockbackPath, "-2");
    const knocked = await request("POST", `${base}/act`, token, {
      action: "move_perimeter",
      message_id: "protocol-act-31",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(knocked.body.status, "ok", knocked.body.reason);
    assert.deepStrictEqual((await doorStates()).slice(-2), ["true", "false"]);
    fs.rmSync(knockbackPath);
    // Knocked past the settlement door to the outside of its wall, the bot does
    // not stand there: the next sprint step walks back to the door and goes in.
    fs.writeFileSync(placeBotPath, `${settleX + 1.5},${settleY},${areas.settlement.bounds.min[2] - 1.5}`);
    const outsideWall = await request("POST", `${base}/act`, token, {
      action: "sprint_route",
      message_id: "protocol-act-32",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(outsideWall.body.status, "ok", outsideWall.body.reason);
    assert.deepStrictEqual(outsideWall.body.position, [settleX + 1, settleY, settleZ]);
    assert.deepStrictEqual(settlementStates(), ["true", "false"]);
    // Walking up the road to the closed settlement door, the bot opens it on the
    // move and goes straight through without stopping to line up (no pathfinder
    // walk), then shuts it behind.
    const pathGoals = () => [...childOutput.matchAll(/mock path goal/g)].length;
    fs.writeFileSync(placeBotPath, `${settleX - 1.5},${settleY},${settleZ + 0.5}`);
    let goalsBefore = pathGoals();
    const onTheMove = await request("POST", `${base}/act`, token, {
      action: "sprint_route",
      message_id: "protocol-act-33",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(onTheMove.body.status, "ok", onTheMove.body.reason);
    assert.deepStrictEqual(onTheMove.body.position, [settleX + 1, settleY, settleZ]);
    assert.deepStrictEqual(settlementStates(), ["true", "false", "true", "false"]);
    assert.strictEqual(pathGoals() - goalsBefore, 0);
    // Held in the doorway on the move, as by a mob in the way, the bot falls back
    // to lining up and trying again, gets through and shuts the door. (The mock
    // holds the first walk up the road too, so it holds twice.)
    fs.writeFileSync(placeBotPath, `${settleX - 1.5},${settleY},${settleZ + 0.5}`);
    fs.writeFileSync(doorwayBlocksPath, "2");
    goalsBefore = pathGoals();
    const fellBack = await request("POST", `${base}/act`, token, {
      action: "sprint_route",
      message_id: "protocol-act-34",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(fellBack.body.status, "ok", fellBack.body.reason);
    assert.deepStrictEqual(fellBack.body.position, [settleX + 1, settleY, settleZ]);
    assert.deepStrictEqual(settlementStates().slice(-2), ["true", "false"]);
    assert.ok(pathGoals() - goalsBefore > 0, "the fallback lines up with the pathfinder");
    fs.rmSync(doorwayBlocksPath, { force: true });
    // Killed in the hall doorway, the bot stops trying the door from the
    // respawn point: the step is refused at once as a death, naming where it
    // died, and the door is shut behind it.
    fs.writeFileSync(placeBotPath, areas.hall.player_start.join(","));
    fs.writeFileSync(diePath, "1");
    const dyingStarted = Date.now();
    const died = await request("POST", `${base}/act`, token, {
      action: "move_perimeter",
      message_id: "protocol-act-35",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(died.body.status, "error");
    // The refusal says what the bot was doing at the door and which mobs were near.
    assert.strictEqual(died.body.reason, `player_died: at ${at(doorX - 0.5, doorY, doorZ + 0.5)} during move_perimeter `
      + `(walking through ${doorX},${doorY},${doorZ}, attempt 1); mobs near: none`);
    assert.ok(Date.now() - dyingStarted < 5000, `dying step took ${Date.now() - dyingStarted} ms`);
    assert.deepStrictEqual((await doorStates()).slice(-2), ["true", "false"]);
    const afterDeath = await request("POST", `${base}/observe`, token, {
      message_id: "protocol-observe-36",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(afterDeath.body.deaths, 1);
    await request("POST", `${base}/stop`, token, {});
    await new Promise((resolve) => child.once("exit", resolve));
    await assert.rejects(() => request("POST", `${base}/observe`, token, {}));
  } finally {
    if (!child.killed) child.kill("SIGTERM");
  }
  try {
    await checkStartGuards(mockDir, profilePath);
  } finally {
    fs.rmSync(mockDir, { recursive: true, force: true });
  }
}

// Start the bot with extra environment and profile settings; resolve with its
// exit code and output once it exits.
function runBot(mockDir, profile, extraEnv) {
  const profilePath = path.join(mockDir, "guard-profile.json");
  fs.writeFileSync(profilePath, JSON.stringify(profile));
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, ["index.js"], {
      cwd: __dirname,
      env: {
        ...process.env,
        NODE_PATH: mockDir,
        NODE_OPTIONS: `--require ${path.join(mockDir, "preload.js")}`,
        SUBREP_BOT_TOKEN: "protocol-test-token",
        SUBREP_SERVER_PROFILE: profilePath,
        SUBREP_BOT_ACCOUNT: "",
        SUBREP_BOT_AUTH_CACHE: "",
        ...extraEnv,
      },
      stdio: ["ignore", "pipe", "pipe"],
    });
    let output = "";
    child.stdout.on("data", (data) => { output += data.toString(); });
    child.stderr.on("data", (data) => { output += data.toString(); });
    const timer = setTimeout(() => {
      child.kill("SIGTERM");
      reject(new Error(`bot did not exit: ${output}`));
    }, 5000);
    child.on("exit", (code) => {
      clearTimeout(timer);
      resolve({ code, output });
    });
  });
}

async function checkStartGuards(mockDir, offlineProfilePath) {
  const offline = JSON.parse(fs.readFileSync(offlineProfilePath, "utf8"));
  const paid = { ...offline, online_mode: true, bot_auth: "microsoft" };
  const noAccount = await runBot(mockDir, paid, {});
  assert.strictEqual(noAccount.code, 1);
  assert.match(noAccount.output, /needs SUBREP_BOT_ACCOUNT and SUBREP_BOT_AUTH_CACHE/);

  const cacheInRepo = await runBot(mockDir, paid, {
    SUBREP_BOT_ACCOUNT: "player@example.com",
    SUBREP_BOT_AUTH_CACHE: path.join(__dirname, "auth-cache"),
  });
  assert.strictEqual(cacheInRepo.code, 1);
  assert.match(cacheInRepo.output, /must be outside the repository/);

  const outsideCache = path.join(mockDir, "auth-cache");
  const firstSignIn = await runBot(mockDir, paid, {
    SUBREP_BOT_ACCOUNT: "player@example.com",
    SUBREP_BOT_AUTH_CACHE: outsideCache,
    MOCK_MSA_CODE: "1",
  });
  assert.strictEqual(firstSignIn.code, 1);
  assert.match(firstSignIn.output, /mock login username=player@example\.com auth=microsoft/);
  assert.match(firstSignIn.output, /Microsoft sign-in is needed: run the bot once by hand/);
  assert.doesNotMatch(firstSignIn.output, /mock device code/);

  const noDecisionsFile = await runBot(mockDir, offline, { SUBREP_VIEWER: "1", MOCK_VIEWER: "1" });
  assert.strictEqual(noDecisionsFile.code, 1);
  assert.match(noDecisionsFile.output, /SUBREP_VIEWER=1 needs SUBREP_LIVE_DECISIONS/);

  const noViewer = await runBot(mockDir, offline, {
    SUBREP_VIEWER: "1", SUBREP_LIVE_DECISIONS: path.join(mockDir, "live.jsonl"), MOCK_VIEWER: "missing",
  });
  assert.strictEqual(noViewer.code, 1);
  assert.match(noViewer.output, /SUBREP_VIEWER=1 needs prismarine-viewer: Cannot find module 'prismarine-viewer'/);
  await checkSidebar(mockDir, offlineProfilePath);
}

// With the viewer on, the sidebar page and the live decisions file are served
// on 127.0.0.1 only, and the 3D view is started.
async function checkSidebar(mockDir, profilePath) {
  const livePath = path.join(mockDir, "live.jsonl");
  const child = spawn(process.execPath, ["index.js"], {
    cwd: __dirname,
    env: {
      ...process.env,
      NODE_PATH: mockDir,
      NODE_OPTIONS: `--require ${path.join(mockDir, "preload.js")}`,
      SUBREP_BOT_TOKEN: "protocol-test-token",
      SUBREP_SERVER_PROFILE: profilePath,
      SUBREP_VIEWER: "1",
      SUBREP_LIVE_DECISIONS: livePath,
      MOCK_VIEWER: "1",
    },
    stdio: ["ignore", "pipe", "pipe"],
  });
  let output = "";
  child.stdout.on("data", (data) => { output += data.toString(); });
  child.stderr.on("data", (data) => { output += data.toString(); });
  const get = (url) => new Promise((resolve, reject) => {
    http.get(url, (response) => {
      let body = "";
      response.on("data", (chunk) => { body += chunk; });
      response.on("end", () => resolve({ statusCode: response.statusCode, body }));
    }).on("error", reject);
  });
  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`sidebar did not start: ${output}`)), 5000);
      const check = setInterval(() => {
        if (output.includes("Decisions sidebar on http://127.0.0.1:3001") && output.includes("mock viewer port=3000")) {
          clearTimeout(timer);
          clearInterval(check);
          resolve();
        }
      }, 50);
    });
    assert.ok(output.includes(`showing ${livePath}`));

    const page = await get("http://127.0.0.1:3001/");
    assert.strictEqual(page.statusCode, 200);
    assert.match(page.body, /<iframe id="view" src="http:\/\/localhost:3000"/);
    assert.match(page.body, /SubRep: live village night/);
    assert.doesNotMatch(page.body, /__VIEWER_PORT__/);

    const status = await get("http://127.0.0.1:3001/status");
    assert.strictEqual(status.statusCode, 200);
    const { started, viewer_ready: viewerReady } = JSON.parse(status.body);
    assert.strictEqual(typeof started, "number");
    assert.strictEqual(viewerReady, true);

    const empty = await get("http://127.0.0.1:3001/decisions");
    assert.deepStrictEqual([empty.statusCode, empty.body], [200, ""]);
    const lines = '{"night": 0, "index": 0}\n{"night": 0, "index": 0, "effect": {"steps": 3}}\n';
    fs.writeFileSync(livePath, lines);
    const live = await get("http://127.0.0.1:3001/decisions");
    assert.deepStrictEqual([live.statusCode, live.body], [200, lines]);
    assert.strictEqual((await get("http://127.0.0.1:3001/other")).statusCode, 404);
  } finally {
    child.kill("SIGTERM");
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
