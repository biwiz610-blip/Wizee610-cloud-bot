# Wizee610 cloud bot setup

## 1. Get your keys
1. Twelve Data: register at https://twelvedata.com/register (free Basic plan) and copy the API key.
2. Telegram: message @BotFather, send /newbot, copy the token. Then send any message to your new bot.
3. Chat ID: message @userinfobot and copy the number.

## 2. Create the repository
1. On github.com create a **public** repository, for example `wizee610-bot`.
2. Upload `bot.py` and `requirements.txt` (Add file, Upload files).
3. Add file, Create new file. Name it exactly `.github/workflows/signals.yml` and paste in the contents of `signals.yml`.

## 3. Add secrets
Settings, Secrets and variables, Actions, New repository secret:
- `TWELVEDATA_API_KEY`
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

Never paste these into a file.

## 4. Test
Actions tab, Wizee610 signals, Run workflow, tick "Send a Telegram test message".
You should get the test message, then one "watching" message for 5M and one for 15M.
If the run is red, open it and read the line under `python bot.py`.

## 5. Make it run on time (recommended)
GitHub's own schedule is often late. A free cron-job.org account can trigger it every 5 minutes.
1. GitHub, Settings (your account), Developer settings, Fine-grained tokens. Give it access to this repository only, with permission **Actions: Read and write**. Note its expiry date.
2. On cron-job.org create a job:
   - URL: `https://api.github.com/repos/YOUR_USERNAME/wizee610-bot/actions/workflows/signals.yml/dispatches`
   - Schedule: minutes 1,6,11,16,21,26,31,36,41,46,51,56
   - Method: POST
   - Headers: `Authorization: Bearer YOUR_TOKEN` and `Accept: application/vnd.github+json`
   - Body: `{"ref":"main"}`

## Limits to know
- The repository is public, so your code and `state.json` (open trade levels) are visible. Secrets are not.
- Twelve Data free: 800 requests a day. Each symbol uses up to about 384, so two symbols at most. It is not licensed for commercial use, so do not resell the signals.
- GitHub's terms restrict Actions use that is unrelated to developing or publishing the repository's software. A scheduled signal bot is a grey area and GitHub could disable it.
- Signals will not match TradingView exactly (different price feed; forex and gold have no volume on this feed, so the score is out of 5 and the minimum is one lower).
- Higher timeframe lock and filters are fixed to the optimized preset. Edit the top of `bot.py` to change them.
- The bot pauses over the weekend for forex and gold. On market holidays such as 25 December it starts up normally but sends no signals.
- On the first run it only records the current position of the market. The first signal may take until the next trend change in that direction.
- If the first run reports a data error for XAU/USD, your free plan does not include it. Change `SYMBOLS` in `signals.yml` to `"EUR/USD"`, and `COST` to match.
