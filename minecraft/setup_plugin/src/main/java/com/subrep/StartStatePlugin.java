package com.subrep;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import org.bukkit.Bukkit;
import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.World;
import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.Listener;
import org.bukkit.event.player.PlayerJoinEvent;
import org.bukkit.inventory.ItemStack;
import org.bukkit.inventory.meta.PotionMeta;
import org.bukkit.plugin.java.JavaPlugin;
import org.bukkit.potion.PotionType;

public final class StartStatePlugin extends JavaPlugin implements Listener {
    private static final String PROFILE_ENV = "SUBREP_SERVER_PROFILE";
    private static final String PLAYER_NAME_PATTERN = "[A-Za-z0-9_]{3,16}";
    private String botName;

    @Override
    public void onEnable() {
        botName = loadBotName();
        if (botName == null) {
            getServer().getPluginManager().disablePlugin(this);
            return;
        }
        getServer().getPluginManager().registerEvents(this, this);
    }

    // The bot's name comes from the server profile (profile.json in the server
    // directory, or the path in SUBREP_SERVER_PROFILE), the one file that differs
    // between the free and the paid server.
    private String loadBotName() {
        String configured = System.getenv(PROFILE_ENV);
        Path path = configured != null ? Paths.get(configured) : Paths.get("profile.json");
        try (Reader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            JsonObject profile = JsonParser.parseReader(reader).getAsJsonObject();
            String name = profile.get("bot_username").getAsString();
            if (!name.matches(PLAYER_NAME_PATTERN)) {
                throw new IllegalStateException("bot_username is not a valid player name: " + name);
            }
            return name;
        } catch (IOException | RuntimeException error) {
            getLogger().severe("Cannot read the server profile " + path + ": " + error.getMessage());
            return null;
        }
    }

    @EventHandler
    public void onPlayerJoin(PlayerJoinEvent event) {
        Player player = event.getPlayer();
        if (!botName.equals(player.getName())) {
            return;
        }
        Bukkit.getScheduler().runTask(this, () -> applyStartState(player));
    }

    private void applyStartState(Player player) {
        World world = Bukkit.getWorld("world");
        if (world == null) {
            getLogger().severe("world is not loaded; start state was not applied");
            return;
        }
        player.teleport(new Location(world, 40.5, 64, 0.5));
        player.setHealth(20.0);
        player.setFoodLevel(14);
        player.setSaturation(0.0f);
        player.setExhaustion(0.0f);
        player.getInventory().clear();
        player.getInventory().setArmorContents(new ItemStack[] {
            new ItemStack(Material.IRON_BOOTS),
            null,
            null,
            new ItemStack(Material.IRON_HELMET)
        });
        give(player, Material.EMERALD, 20);
        give(player, Material.TORCH, 4);
        give(player, Material.CHARCOAL, 2);
        give(player, Material.COAL, 4);
        give(player, Material.IRON_BLOCK, 4);
        give(player, Material.CARVED_PUMPKIN, 1);
        give(player, Material.COOKED_MUTTON, 3);
        give(player, Material.GOLDEN_APPLE, 1);
        // A splash potion of weakness and the golden apple are one cure kit.
        ItemStack weakness = new ItemStack(Material.SPLASH_POTION);
        PotionMeta potion = (PotionMeta) weakness.getItemMeta();
        potion.setBasePotionType(PotionType.WEAKNESS);
        weakness.setItemMeta(potion);
        player.getInventory().addItem(weakness);
        give(player, Material.BOW, 1);
        give(player, Material.ARROW, 8);
        give(player, Material.STICK, 16);
        give(player, Material.OAK_FENCE_GATE, 4);
        getLogger().info("Applied deterministic start state to " + botName);
    }

    private void give(Player player, Material material, int amount) {
        player.getInventory().addItem(new ItemStack(material, amount));
    }
}
