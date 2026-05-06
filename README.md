# 🎯 Bloxflip Mines Predictor Bot

A Discord bot that reads your live Bloxflip Mines game state via your `app.rt` token and predicts safe tiles using 10 different algorithms.

---

## ⚙️ Setup

### 1. Install Python 3.10+
Download from https://python.org

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Create a Discord Bot
1. Go to https://discord.com/developers/applications
2. New Application → Bot → Reset Token → copy it
3. Enable **Message Content Intent** under Bot → Privileged Gateway Intents
4. OAuth2 → URL Generator → scopes: `bot` + `applications.commands`
5. Permissions: `Send Messages`, `Embed Links`, `Use Slash Commands`
6. Invite the bot to your server using the generated URL

### 4. Set your token
Open `bot.py` and replace:
```python
BOT_TOKEN = "YOUR_DISCORD_BOT_TOKEN_HERE"
```
with your actual Discord bot token.

### 5. Run
```bash
python bot.py
```

---

## 🔑 Getting your Bloxflip app.rt token

1. Open **Bloxflip.com** in Chrome/Firefox
2. Press **F12** → DevTools → **Application** tab
3. Left sidebar: **Cookies** → `https://bloxflip.com`
4. Find the cookie named `app.rt`
5. Copy its **Value**
6. In Discord: `/link <paste value here>`

---

## 📋 Commands

| Command | Description |
|---|---|
| `/link <token>` | Link your Bloxflip app.rt token |
| `/unlink` | Remove your token |
| `/status` | Check if you're in an active game |
| `/predict` | Predict safe tiles for your current game |
| `/algorithms` | List all 10 prediction algorithms |
| `/algorithm <1-10>` | Switch prediction algorithm |
| `/help` | Show help |

---

## 🧠 Algorithms

| # | Name | Description |
|---|---|---|
| 1 | **Markov Chain** | Spatial transition probabilities from revealed neighbors |
| 2 | **Monte Carlo** | 5000 simulated mine placements, count safe frequency |
| 3 | **Bayesian Inference** | Prior + evidence from revealed neighbors → posterior |
| 4 | **Entropy Minimization** | Maximize information gain per tile click |
| 5 | **Edge Avoidance** | Prefer inner cells with higher neighbor counts |
| 6 | **Corner Priority** | Corners have fewest neighbors = lowest conditional risk |
| 7 | **Diagonal Pattern** | Anti-cluster diagonal traversal |
| 8 | **Snake Pattern** | Nonce-seeded row-by-row sweep |
| 9 | **Spiral Sweep** | Outer-to-inner spiral to map mine distribution |
| 10 | **Cluster Analysis** | BFS clustering; prefer isolated hidden tiles |

---

## 🗺️ Grid Legend

```
✅ = Top recommended tile (click this first)
🟩 = Predicted safe tile
⬜ = Already revealed (safely clicked)
🟥 = Unknown / unanalyzed
```

---

## ⚠️ Disclaimer
This is a probability-based prediction tool. No tool can guarantee perfect prediction on a provably-fair RNG game. Use at your own risk.
