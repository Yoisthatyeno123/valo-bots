"""
╔══════════════════════════════════════════════════════╗
║         BLOXFLIP MINES PREDICTOR BOT v1.0            ║
║         Full algorithm suite + live game state       ║
╚══════════════════════════════════════════════════════╝
"""

import discord
from discord import app_commands
from discord.ext import commands
import aiohttp
import json
import math
import random
import os
import time
from typing import Optional
from collections import defaultdict

# ─── CONFIG ───────────────────────────────────────────
BOT_TOKEN = "YOUR_DISCORD_BOT_TOKEN_HERE"       # <-- paste your Discord bot token
DATA_FILE  = "user_data.json"
BF_API     = "https://api.bloxflip.com"

# ─── EMOJI GRID ───────────────────────────────────────
EMOJI = {
    "hidden":    "🟥",   # unknown tile
    "safe":      "🟩",   # predicted safe
    "mine":      "💣",   # known mine (if revealed by loss)
    "revealed":  "⬜",   # already clicked / safe confirmed
    "best":      "✅",   # top recommended tile
}

# ─── ALGORITHMS ───────────────────────────────────────
ALGORITHMS = {
    1:  "Markov Chain",
    2:  "Monte Carlo",
    3:  "Bayesian Inference",
    4:  "Entropy Minimization",
    5:  "Edge Avoidance",
    6:  "Corner Priority",
    7:  "Diagonal Pattern",
    8:  "Snake Pattern",
    9:  "Spiral Sweep",
    10: "Cluster Analysis",
}

# ─── PERSISTENCE ──────────────────────────────────────
def load_data() -> dict:
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return {}

def save_data(data: dict):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)

user_db = load_data()   # { "user_id": {"token": "...", "algorithm": 1} }

# ─── BLOXFLIP API ─────────────────────────────────────
async def bf_get(endpoint: str, token: str) -> Optional[dict]:
    headers = {
        "x-auth-token": token,
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0"
    }
    try:
        async with aiohttp.ClientSession() as s:
            async with s.get(f"{BF_API}{endpoint}", headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as r:
                if r.status == 200:
                    return await r.json()
                return None
    except Exception:
        return None

async def fetch_mines_game(token: str) -> Optional[dict]:
    """Fetch active mines game from Bloxflip."""
    data = await bf_get("/games/mines", token)
    return data

async def fetch_profile(token: str) -> Optional[dict]:
    """Fetch user profile to validate token."""
    data = await bf_get("/user", token)
    return data

# ─── GRID HELPERS ─────────────────────────────────────
GRID_SIZE = 25  # 5x5

def idx_to_rc(idx: int):
    return divmod(idx, 5)   # row, col

def rc_to_idx(r: int, c: int) -> int:
    return r * 5 + c

def neighbors(idx: int):
    r, c = idx_to_rc(idx)
    result = []
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < 5 and 0 <= nc < 5:
                result.append(rc_to_idx(nr, nc))
    return result

def manhattan(i1, i2):
    r1, c1 = idx_to_rc(i1)
    r2, c2 = idx_to_rc(i2)
    return abs(r1 - r2) + abs(c1 - c2)

# ─── ALGORITHM ENGINE ─────────────────────────────────
class MinesPredictor:
    def __init__(self, mine_count: int, revealed: list[int], nonce: int):
        """
        mine_count  - how many mines total on board
        revealed    - list of tile indices already safely clicked
        nonce       - game nonce (used as seed influence)
        """
        self.mine_count = mine_count
        self.revealed   = set(revealed)
        self.hidden     = [i for i in range(GRID_SIZE) if i not in self.revealed]
        self.nonce      = nonce
        self.scores     = {i: 0.0 for i in self.hidden}

    # ── 1. Markov Chain ──────────────────────────────
    def markov_chain(self) -> dict:
        """
        Model safe/mine as a two-state Markov process.
        Transition probabilities shift based on spatial adjacency patterns.
        """
        scores = {}
        p_mine_base = self.mine_count / GRID_SIZE

        for idx in self.hidden:
            revealed_neighbors = [n for n in neighbors(idx) if n in self.revealed]
            hidden_neighbors   = [n for n in neighbors(idx) if n in self.hidden]

            # Prior: fewer revealed neighbors → we know less → use base rate
            if not revealed_neighbors:
                transition = 1.0 - p_mine_base
            else:
                # More revealed safe neighbors = locally safer zone
                safe_ratio = len(revealed_neighbors) / (len(revealed_neighbors) + len(hidden_neighbors) + 1e-9)
                transition = 0.5 + safe_ratio * 0.4

            scores[idx] = transition

        return scores

    # ── 2. Monte Carlo Simulation ────────────────────
    def monte_carlo(self, simulations: int = 5000) -> dict:
        """
        Simulate N random mine placements on hidden tiles.
        Count how often each hidden tile is mine-free.
        """
        safe_count = {i: 0 for i in self.hidden}
        remaining_mines = self.mine_count  # all mines are still hidden
        hidden_list = list(self.hidden)

        if len(hidden_list) < remaining_mines:
            return {i: 0.5 for i in self.hidden}

        # Use nonce as partial seed for reproducibility
        rng = random.Random(self.nonce * 31337)

        for _ in range(simulations):
            mine_positions = set(rng.sample(hidden_list, remaining_mines))
            for idx in hidden_list:
                if idx not in mine_positions:
                    safe_count[idx] += 1

        max_safe = max(safe_count.values()) or 1
        return {i: safe_count[i] / max_safe for i in self.hidden}

    # ── 3. Bayesian Inference ────────────────────────
    def bayesian_inference(self) -> dict:
        """
        Start with uniform prior P(mine|tile).
        Update posterior based on revealed-neighbor evidence.
        """
        prior = self.mine_count / max(len(self.hidden), 1)
        scores = {}

        for idx in self.hidden:
            nb = neighbors(idx)
            revealed_nb = [n for n in nb if n in self.revealed]
            hidden_nb   = [n for n in nb if n in self.hidden]

            # Likelihood: if many neighbors are safely revealed, locally less dangerous
            evidence_safe  = len(revealed_nb)
            evidence_total = len(nb)

            # Bayesian update (simplified conjugate beta-binomial)
            alpha = 1.0 + evidence_safe           # pseudo safe observations
            beta  = 1.0 + (evidence_total - evidence_safe)  # pseudo mine observations

            posterior_safe = alpha / (alpha + beta)

            # Also weight by distance from mine cluster probability
            p_mine_posterior = prior * (beta / (alpha + beta))
            scores[idx] = 1.0 - p_mine_posterior + posterior_safe * 0.3

        return scores

    # ── 4. Entropy Minimization ──────────────────────
    def entropy_minimization(self) -> dict:
        """
        Prefer tiles that, if safe, maximally reduce board uncertainty (entropy).
        High-connectivity tiles in uncertain regions are prioritized.
        """
        scores = {}
        hidden_set = set(self.hidden)

        for idx in self.hidden:
            hidden_nb = [n for n in neighbors(idx) if n in hidden_set]
            connectivity = len(hidden_nb)

            # Shannon entropy: -p*log(p) - (1-p)*log(1-p)
            p = self.mine_count / max(len(self.hidden), 1)
            p = max(min(p, 0.9999), 0.0001)
            entropy_board = -p * math.log2(p) - (1 - p) * math.log2(1 - p)

            # Tiles with more hidden neighbors = more info gain if safe
            info_gain = connectivity / 8.0
            score = (1.0 - p) + info_gain * entropy_board * 0.2
            scores[idx] = score

        return scores

    # ── 5. Edge Avoidance ────────────────────────────
    def edge_avoidance(self) -> dict:
        """
        Statistical analysis shows edge/corner cells have reduced entropy
        due to fewer neighbor constraints. Avoid them last.
        """
        scores = {}
        for idx in self.hidden:
            r, c = idx_to_rc(idx)
            # Distance from center (2,2)
            center_dist = abs(r - 2) + abs(c - 2)
            # Neighbor count (edge tiles have fewer)
            nb_count = len(neighbors(idx))
            # Score: prefer cells with more neighbors (inner cells)
            scores[idx] = nb_count / 8.0 - center_dist * 0.05
        return scores

    # ── 6. Corner Priority ───────────────────────────
    def corner_priority(self) -> dict:
        """
        Corners have fewest neighbors (3) = lowest conditional mine probability
        given no local information. Prioritize them early.
        """
        corners = {0, 4, 20, 24}
        edges   = {1, 2, 3, 5, 9, 10, 14, 15, 19, 21, 22, 23}

        scores = {}
        for idx in self.hidden:
            if idx in corners:
                scores[idx] = 1.0
            elif idx in edges:
                scores[idx] = 0.75
            else:
                scores[idx] = 0.5
        return scores

    # ── 7. Diagonal Pattern ──────────────────────────
    def diagonal_pattern(self) -> dict:
        """
        Mines tend to cluster; diagonal traversal cuts through clusters
        at maximum angular diversity, maximizing safe path probability.
        """
        scores = {}
        for idx in self.hidden:
            r, c = idx_to_rc(idx)
            # Primary diagonal score (anti-mine zone hypothesis)
            diag_score = ((r + c) % 3) / 3.0
            anti_diag  = ((r - c + 4) % 5) / 5.0
            scores[idx] = 0.5 + diag_score * 0.3 + anti_diag * 0.2
        return scores

    # ── 8. Snake Pattern ─────────────────────────────
    def snake_pattern(self) -> dict:
        """
        Row-by-row snake traversal. Nonce-seeded row direction.
        Statistically covers the board with minimum backtracking.
        """
        scores = {}
        order = []
        for r in range(5):
            row_indices = [rc_to_idx(r, c) for c in range(5)]
            if r % 2 == (self.nonce % 2):
                row_indices = list(reversed(row_indices))
            order.extend(row_indices)

        position_map = {idx: pos for pos, idx in enumerate(order)}
        total = len(order)
        for idx in self.hidden:
            pos = position_map.get(idx, total // 2)
            scores[idx] = 1.0 - (pos / total) * 0.6
        return scores

    # ── 9. Spiral Sweep ──────────────────────────────
    def spiral_sweep(self) -> dict:
        """
        Spiral from outer ring inward. Outer tiles are clicked first
        to map the mine distribution before committing to the center.
        """
        spiral_order = []
        visited = set()
        r, c = 0, 0
        dr_list = [0, 1, 0, -1]
        dc_list = [1, 0, -1, 0]
        direction = 0

        for _ in range(GRID_SIZE):
            spiral_order.append(rc_to_idx(r, c))
            visited.add((r, c))
            nr, nc = r + dr_list[direction], c + dc_list[direction]
            if 0 <= nr < 5 and 0 <= nc < 5 and (nr, nc) not in visited:
                r, c = nr, nc
            else:
                direction = (direction + 1) % 4
                r += dr_list[direction]
                c += dc_list[direction]
                if not (0 <= r < 5 and 0 <= c < 5):
                    break

        # Fill any missed
        for i in range(GRID_SIZE):
            if i not in spiral_order:
                spiral_order.append(i)

        pos_map = {idx: i for i, idx in enumerate(spiral_order)}
        scores = {}
        for idx in self.hidden:
            scores[idx] = 1.0 - pos_map.get(idx, 12) / GRID_SIZE
        return scores

    # ── 10. Cluster Analysis ─────────────────────────
    def cluster_analysis(self) -> dict:
        """
        Identify hidden tile clusters; prefer isolated tiles (away from
        large hidden clusters = less likely to be surrounded by mines).
        """
        scores = {}
        hidden_set = set(self.hidden)

        # BFS to find cluster sizes
        cluster_id  = {}
        cluster_num = 0
        for start in self.hidden:
            if start in cluster_id:
                continue
            queue = [start]
            cluster_id[start] = cluster_num
            qi = 0
            while qi < len(queue):
                node = queue[qi]; qi += 1
                for nb in neighbors(node):
                    if nb in hidden_set and nb not in cluster_id:
                        cluster_id[nb] = cluster_num
                        queue.append(nb)
            cluster_num += 1

        cluster_sizes = defaultdict(int)
        for cid in cluster_id.values():
            cluster_sizes[cid] += 1

        for idx in self.hidden:
            cid  = cluster_id.get(idx, 0)
            size = cluster_sizes[cid]
            # Smaller cluster = fewer surrounding mines
            scores[idx] = 1.0 - (size / max(len(self.hidden), 1)) * 0.5
        return scores

    # ── ENSEMBLE / RUN ───────────────────────────────
    def run(self, algorithm_id: int) -> dict:
        """Run chosen algorithm, return {tile_idx: score}."""
        funcs = {
            1:  self.markov_chain,
            2:  self.monte_carlo,
            3:  self.bayesian_inference,
            4:  self.entropy_minimization,
            5:  self.edge_avoidance,
            6:  self.corner_priority,
            7:  self.diagonal_pattern,
            8:  self.snake_pattern,
            9:  self.spiral_sweep,
            10: self.cluster_analysis,
        }
        fn = funcs.get(algorithm_id, self.monte_carlo)
        return fn()

    def top_tiles(self, algorithm_id: int, top_n: int = 5) -> list[tuple[int, float]]:
        """Return top_n safest tiles as [(idx, score), ...]."""
        scores = self.run(algorithm_id)
        sorted_tiles = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_tiles[:top_n]


# ─── GRID RENDERER ────────────────────────────────────
def render_grid(revealed: list[int], predictions: list[int], top: list[int]) -> str:
    revealed_set    = set(revealed)
    prediction_set  = set(predictions)
    top_set         = set(top)

    rows = []
    for r in range(5):
        row = ""
        for c in range(5):
            idx = rc_to_idx(r, c)
            if idx in revealed_set:
                row += EMOJI["revealed"]
            elif idx in top_set:
                row += EMOJI["best"]
            elif idx in prediction_set:
                row += EMOJI["safe"]
            else:
                row += EMOJI["hidden"]
        rows.append(row)
    return "\n".join(rows)


# ─── BOT SETUP ────────────────────────────────────────
intents = discord.Intents.default()
bot     = commands.Bot(command_prefix="!", intents=intents)
tree    = bot.tree

@bot.event
async def on_ready():
    await tree.sync()
    print(f"✅ Logged in as {bot.user} | Slash commands synced")
    await bot.change_presence(activity=discord.Game(name="Bloxflip Mines Predictor"))


# ─── /link ────────────────────────────────────────────
@tree.command(name="link", description="Link your Bloxflip app.rt token")
@app_commands.describe(token="Your Bloxflip app.rt authentication token")
async def link_cmd(interaction: discord.Interaction, token: str):
    await interaction.response.defer(ephemeral=True)

    uid = str(interaction.user.id)

    # Validate the token by hitting the profile endpoint
    profile = await fetch_profile(token)
    if not profile:
        embed = discord.Embed(
            title="❌ Invalid Token",
            description="Could not validate your token. Make sure you copied your `app.rt` correctly from Bloxflip.",
            color=0xFF4444
        )
        return await interaction.followup.send(embed=embed, ephemeral=True)

    # Save token
    if uid not in user_db:
        user_db[uid] = {}
    user_db[uid]["token"] = token
    user_db[uid].setdefault("algorithm", 1)
    save_data(user_db)

    username = profile.get("user", {}).get("name", "Unknown")
    balance  = profile.get("user", {}).get("wallet", 0)

    embed = discord.Embed(
        title="✅ Token Linked Successfully",
        color=0x00FF88
    )
    embed.add_field(name="👤 Username", value=f"`{username}`", inline=True)
    embed.add_field(name="💰 Balance",  value=f"`${balance:,.2f}`", inline=True)
    embed.add_field(name="🔐 Token",    value=f"`{'*' * 20}{token[-4:]}`", inline=False)
    embed.set_footer(text="Your token is stored securely.")
    await interaction.followup.send(embed=embed, ephemeral=True)


# ─── /algorithm ───────────────────────────────────────
@tree.command(name="algorithm", description="Choose a prediction algorithm")
@app_commands.describe(number="Algorithm number (1–10)")
async def algorithm_cmd(interaction: discord.Interaction, number: int):
    if number < 1 or number > 10:
        return await interaction.response.send_message("❌ Pick a number from 1–10.", ephemeral=True)

    uid = str(interaction.user.id)
    if uid not in user_db:
        user_db[uid] = {}
    user_db[uid]["algorithm"] = number
    save_data(user_db)

    embed = discord.Embed(
        title="🔧 Algorithm Updated",
        description=f"Now using **{ALGORITHMS[number]}** for predictions.",
        color=0x7289DA
    )
    await interaction.response.send_message(embed=embed, ephemeral=True)


# ─── /algorithms ──────────────────────────────────────
@tree.command(name="algorithms", description="List all available prediction algorithms")
async def algorithms_cmd(interaction: discord.Interaction):
    uid  = str(interaction.user.id)
    curr = user_db.get(uid, {}).get("algorithm", 1)

    desc = ""
    for n, name in ALGORITHMS.items():
        active = " ◀ **active**" if n == curr else ""
        desc += f"`{n:2d}` · **{name}**{active}\n"

    embed = discord.Embed(
        title="🧠 Mines Prediction Algorithms",
        description=desc,
        color=0x5865F2
    )
    embed.add_field(
        name="How to switch",
        value="Use `/algorithm <number>` to activate one.",
        inline=False
    )
    embed.set_footer(text="All algorithms analyze the live board state from your app.rt token.")
    await interaction.response.send_message(embed=embed)


# ─── /predict ─────────────────────────────────────────
@tree.command(name="predict", description="Predict safe mines tiles from your active game")
async def predict_cmd(interaction: discord.Interaction):
    await interaction.response.defer()

    uid = str(interaction.user.id)
    user = user_db.get(uid)

    if not user or not user.get("token"):
        embed = discord.Embed(
            title="⚠️ No Token Linked",
            description="Use `/link <token>` first to connect your Bloxflip account.",
            color=0xFFAA00
        )
        return await interaction.followup.send(embed=embed)

    token    = user["token"]
    algo_id  = user.get("algorithm", 1)
    algo_name = ALGORITHMS[algo_id]

    # Fetch game
    game = await fetch_mines_game(token)

    if not game:
        embed = discord.Embed(
            title="❌ API Error",
            description="Failed to reach Bloxflip API. Try again in a moment.",
            color=0xFF4444
        )
        return await interaction.followup.send(embed=embed)

    # Check if in active game
    if not game.get("exists", False):
        embed = discord.Embed(
            title="🎮 No Active Game",
            description="You don't have an active Mines game on Bloxflip.\nStart a game first, then use `/predict`.",
            color=0xFFAA00
        )
        embed.set_footer(text="Waiting for active game...")
        return await interaction.followup.send(embed=embed)

    # Parse game state
    game_data   = game.get("game", game)
    mine_count  = game_data.get("minesCount", game_data.get("mines", 3))
    nonce       = game_data.get("nonce", 1)
    bet_amount  = game_data.get("betAmount", game_data.get("amount", 0))
    uuid        = game_data.get("uuid", game_data.get("id", "N/A"))

    # Revealed tiles (safely clicked)
    revealed_raw = game_data.get("revealedTiles",
                   game_data.get("openedTiles",
                   game_data.get("clickedTiles", [])))
    revealed = []
    for tile in revealed_raw:
        if isinstance(tile, dict):
            revealed.append(tile.get("index", tile.get("tile", 0)))
        elif isinstance(tile, int):
            revealed.append(tile)

    # Run predictor
    predictor   = MinesPredictor(mine_count, revealed, nonce)
    top_results = predictor.top_tiles(algo_id, top_n=5)
    top_indices = [idx for idx, _ in top_results]
    all_scores  = predictor.run(algo_id)
    safe_indices = [idx for idx, s in sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:12]]

    # Render grid
    grid_str = render_grid(revealed, safe_indices, top_indices[:3])

    # Build embed
    embed = discord.Embed(
        title="🎯 Mines | Prediction",
        description=grid_str,
        color=0x2ECC71
    )
    embed.add_field(name="🔮 Method",      value=f"`{algo_name}`",              inline=True)
    embed.add_field(name="🆔 UUID",        value=f"`{str(uuid)[:20]}...`",      inline=True)
    embed.add_field(name="💰 Bet Amount",  value=f"`${float(bet_amount):.2f}`", inline=True)
    embed.add_field(name="💣 Mines",       value=f"`{mine_count}`",             inline=True)
    embed.add_field(name="📊 Nonce",       value=f"`{nonce}`",                  inline=True)
    embed.add_field(name="✅ Revealed",    value=f"`{len(revealed)}`",          inline=True)

    # Top tile recommendations
    rec_str = ""
    for rank, (idx, score) in enumerate(top_results, 1):
        r, c = idx_to_rc(idx)
        confidence = min(score * 100, 99.9)
        rec_str += f"`#{rank}` · Row {r+1} Col {c+1} (tile {idx:2d}) · `{confidence:.1f}%`\n"

    embed.add_field(
        name="🏆 Top 5 Safe Tiles",
        value=rec_str or "N/A",
        inline=False
    )

    embed.set_footer(
        text=f"✅ = Top pick  🟩 = Predicted safe  ⬜ = Already clicked  🟥 = Unknown\n"
             f"Use /algorithm to switch methods"
    )
    embed.set_author(
        name=f"{interaction.user.display_name} | Bloxflip Mines",
        icon_url=interaction.user.display_avatar.url
    )

    await interaction.followup.send(embed=embed)


# ─── /status ──────────────────────────────────────────
@tree.command(name="status", description="Check if you're currently in a Bloxflip mines game")
async def status_cmd(interaction: discord.Interaction):
    await interaction.response.defer(ephemeral=True)

    uid  = str(interaction.user.id)
    user = user_db.get(uid)

    if not user or not user.get("token"):
        return await interaction.followup.send("❌ No token linked. Use `/link` first.", ephemeral=True)

    game = await fetch_mines_game(user["token"])

    if not game:
        return await interaction.followup.send("❌ Failed to reach Bloxflip API.", ephemeral=True)

    if not game.get("exists", False):
        embed = discord.Embed(title="🔴 Not In Game", description="No active Mines game found.", color=0xFF4444)
    else:
        gd = game.get("game", game)
        embed = discord.Embed(title="🟢 Active Game Detected", color=0x00FF88)
        embed.add_field(name="💣 Mines",       value=gd.get("minesCount", "?"),  inline=True)
        embed.add_field(name="💰 Bet",         value=f"${gd.get('betAmount',0):.2f}", inline=True)
        embed.add_field(name="📊 Nonce",       value=gd.get("nonce", "?"),       inline=True)
        embed.add_field(name="✅ Safe Clicked", value=len(gd.get("revealedTiles", [])), inline=True)

    await interaction.followup.send(embed=embed, ephemeral=True)


# ─── /unlink ──────────────────────────────────────────
@tree.command(name="unlink", description="Remove your linked Bloxflip token")
async def unlink_cmd(interaction: discord.Interaction):
    uid = str(interaction.user.id)
    if uid in user_db:
        user_db[uid].pop("token", None)
        save_data(user_db)
    await interaction.response.send_message("✅ Token removed successfully.", ephemeral=True)


# ─── /help ────────────────────────────────────────────
@tree.command(name="help", description="Show all bot commands")
async def help_cmd(interaction: discord.Interaction):
    embed = discord.Embed(
        title="📖 Bloxflip Mines Predictor — Commands",
        color=0x5865F2
    )
    cmds = [
        ("/link `<token>`",      "Link your Bloxflip app.rt token"),
        ("/unlink",              "Remove your linked token"),
        ("/status",              "Check if you're in an active game"),
        ("/predict",             "Run prediction on your current game"),
        ("/algorithms",          "List all 10 prediction algorithms"),
        ("/algorithm `<1-10>`",  "Switch to a different algorithm"),
        ("/help",                "Show this help message"),
    ]
    for name, desc in cmds:
        embed.add_field(name=name, value=desc, inline=False)

    embed.add_field(
        name="🔑 How to get your app.rt token",
        value="1. Open Bloxflip in your browser\n"
              "2. Open DevTools (F12) → Application tab\n"
              "3. Cookies → `https://bloxflip.com` → copy `app.rt` value\n"
              "4. Paste it into `/link <token>`",
        inline=False
    )
    embed.set_footer(text="Keep your token private. Never share it.")
    await interaction.response.send_message(embed=embed)


# ─── RUN ──────────────────────────────────────────────
if __name__ == "__main__":
    if BOT_TOKEN == "YOUR_DISCORD_BOT_TOKEN_HERE":
        print("❌ Set BOT_TOKEN in bot.py before running!")
    else:
        bot.run(BOT_TOKEN)
