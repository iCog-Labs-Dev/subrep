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
    bot.entity = {
      position: position(${librarianAt}),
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
    bot.registry = { effects: {} };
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
    bot.entities = { librarian };
    bot.openVillager = async () => {
      const window = {
        trades: [{
          outputs: [{ name: "book" }],
          inputs: [{ name: "emerald" }],
          realPrice: 5,
        }],
        async trade() {
          items.find((item) => item.name === "emerald").count -= 5;
          const book = items.find((item) => item.name === "book");
          if (book) book.count += 1;
          else items.push({ name: "book", count: 1 });
        },
        close() {},
      };
      return window;
    };
    // Each block reports its local x as its light, as prismarine-chunk stores it.
    bot.blockAt = (point) => ({ light: point.x & 15 });
    bot.waitForChunksToLoad = async () => {};
    bot.lookAt = async () => {};
    bot.nearestEntity = () => null;
    bot.setControlState = (control, enabled) => {
      if (control === "forward" && enabled) {
        bot.time.age += 100;
        bot.emit("time");
      }
    };
    bot.loadPlugin = () => {};
    bot.quit = () => bot.emit("end");
    exports.createBot = () => { setImmediate(() => bot.emit("spawn")); return bot; };
  `);
  fs.writeFileSync(path.join(mockDir, "mineflayer-pathfinder", "index.js"), `
    exports.pathfinder = () => {};
    exports.Movements = function() {};
    exports.goals = { GoalBlock: function() {} };
  `);
  fs.writeFileSync(path.join(mockDir, "preload.js"), `
    const Module = require("module");
    const original = Module._load;
    Module._load = function(request, parent, isMain) {
      if (request === "mineflayer") return require(${JSON.stringify(path.join(mockDir, "mineflayer.js"))});
      if (request === "mineflayer-pathfinder") return require(${JSON.stringify(path.join(mockDir, "mineflayer-pathfinder", "index.js"))});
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
    // prismarine-chunk reverses the bytes of each 8-byte light row, so the
    // true light of local x is stored at local 2 * (7 - (x >> 1)) + (x & 1).
    for (const sample of first.body.light_samples) {
      const localX = sample.position[0] & 15;
      assert.strictEqual(sample.light, 2 * (7 - (localX >> 1)) + (localX & 1));
    }
    assert.strictEqual(first.body.book_bought, undefined);
    assert.strictEqual(first.body.inventory.find((item) => item.id === "book"), undefined);

    const second = await request("POST", `${base}/act`, token, {
      action: "buy_book",
      message_id: "protocol-act-12",
      snapshot_id: "dusk_v1",
      world_tick: 12000,
    });
    assert.strictEqual(second.statusCode, 200);
    assert.strictEqual(second.body.book_bought, true);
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
    assert.strictEqual(golem.body.reason, "must_move_to_perimeter");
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
    await request("POST", `${base}/stop`, token, {});
    await new Promise((resolve) => child.once("exit", resolve));
    await assert.rejects(() => request("POST", `${base}/observe`, token, {}));
  } finally {
    if (!child.killed) child.kill("SIGTERM");
    fs.rmSync(mockDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
