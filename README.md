# maia-strength: estimate your chess rating from your moves

`estimate.py` downloads your rated games from Lichess and/or Chess.com. It asks **Maia-3**
(a model of how humans at a given rating actually play) how likely each of your moves is at
ratings 600–2600, and reports the rating that best explains your play. Each platform and
time control is reported separately. The result is an interactive, self-contained HTML
dashboard (light theme) that you can rebuild whenever you have played more games.

```bash
python estimate.py --lichess LICHESS_NAME --chesscom CHESSCOM_NAME --speed all --games 100
python estimate.py YOUR_LICHESS_NAME --speed blitz --games 100      # Lichess only (positional = Lichess)
python estimate.py --chesscom YOUR_CHESSCOM_NAME --speed rapid
```

The report goes to `reports/<names>.html`, with a JSON summary next to it. Every run
rebuilds the report. Downloads, Maia scores and engine evaluations are cached, so a re-run
only processes new games.

### The dashboard

The page carries no dated commentary: every number comes from the data embedded in it, so
a rebuild is all an update needs.

- **Recent games per row.** A control at the top picks how many of the most recent games
  each row uses (10, 25, 50, 100 by default, all, or any number). The page recomputes the
  estimate, its resampled range, the method-error range, reliability, the opponent
  comparison, mistakes, standout games, the move cards and the explorer for that window.
  `estimate.py` stores each game's likelihood curve so this works without Python. The
  choice is remembered in the browser.
- **The first pool shown** is the one with the most games in the 60 days before your
  latest game.
- **Explainers.** Each section has an "i" link that opens a short explanation of what it
  shows and how to read it.
- **Strength over time** always uses every game in the pool; the chosen window is shaded
  on it, and you can drag to compare any other stretch.

### Daily updates on GitHub Pages

`.github/workflows/update.yml` rebuilds the dashboard and publishes it with GitHub Pages
(Settings → Pages → Source: GitHub Actions). It runs:
- every day at 08:07 UTC (2:07 a.m. in Chicago in winter, 3:07 a.m. in summer; GitHub
  schedules are in UTC and don't follow daylight saving time). GitHub starts scheduled runs
  on a best-effort basis: they often begin hours late, and now and then one is skipped. A
  late or skipped run loses nothing, because the next run picks up every game since the
  last one;
- whenever the analysis code or the stored validation results change on `main`;
- on demand: the page's "Check for new games" link opens the workflow on GitHub, where
  "Run workflow" starts it (you need to be signed in as the repository's owner).

Each run downloads your newest games, then scores **only the games it hasn't seen**:
on GitHub's free 4-core machines Maia takes about 12 s a game (both modes) and Stockfish
about 4 s more for games Lichess never analysed. Earlier results are kept between runs
with the Actions cache (about 26 MB), so a daily run with a few dozen new games takes
about 10 minutes including setup. The first run, or any run after the cache has gone
(GitHub drops entries unused for 7 days), scores everything again: the first run took
2 h 36 min for 600 games, well inside the job's 5-hour limit. Each scored game is saved
as soon as it is done, so even a run that hits the limit leaves its work for the next one.

To change the accounts, the number of games kept per site and time control, or the
schedule, edit the `env:` block and the `cron:` line at the top of the workflow. The
workflow never runs `validate.py` (see below).

## Install

Python 3.10+.

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch, a much smaller download
pip install -r requirements.txt        # Maia-3 inference code + torch + python-chess
sudo apt-get install stockfish          # win-probability stats for games Lichess never analysed (all Chess.com games)
python tests/test_maia.py               # optional: correctness checks (estimate.py also runs them once per model)
python validate.py all --lichess LICHESS_NAME --chesscom CHESSCOM_NAME   # optional, ~2 h: refit the correction
```

The first run downloads the Maia-3 5M checkpoint (20 MB) from Hugging Face.

The tool connects to:
- `lichess.org`
- `api.chess.com`
- `huggingface.co` and its download CDN

Lichess rejects requests that have no User-Agent, so the tool sends a generic one. If you
set `LICHESS_TOKEN`, it is sent too, which raises Lichess's rate limits. No token is needed.

## Options

| flag | meaning |
|---|---|
| `--lichess NAME…` / `--chesscom NAME…` | accounts; several on one site are pooled |
| `--speed` | `bullet`, `blitz`, `rapid`, a comma list, or `all` (default) |
| `--games N` | most recent N rated standard games per site and speed (default 100) |
| `--model` | Maia-3 model alias (default `maia3-5m`). The correction from `validate.py` is model-specific and is ignored if the model differs. |
| `--bf16` | bfloat16 inference, about 2× faster on CPUs with AMX/AVX512-BF16. Each move's log-probability changes by about 0.02, so fp32 is the default and the validation was run in fp32. |
| `--no-stockfish` | only use Lichess's own server evals for the win-probability charts |
| `--sf-nodes` | Stockfish nodes per position (default 100k) |
| `--no-refresh` | don't download new games; use the cache only |
| `--threads N` | CPU threads for Maia and Stockfish (default 4) |
| `--out PATH` | where to write the page (default `reports/<names>.html`); a JSON summary goes next to it |
| `--update-url URL` / `--schedule TEXT` | add a "Check for new games" link and an "About updates" note to the page (the workflow sets these) |

Runtime on 4 CPU cores (fp32) is about 4 s per game, scoring both players at 21 ratings in
both modes. Stockfish takes about 2 s per game.

## Method

1. **Games.**
   - Lichess: `/api/games/user` with clocks, evals, openings and phase division.
   - Chess.com: the public monthly archives, with clock times read from the PGN `%clk` tags.
   - Both are converted to one internal format.
   - Only rated games from the standard starting position with clock times are kept, and
     only against people: games against Lichess BOT accounts (which may be rated) are dropped.
     Games against a site's built-in computer are never rated, so the rated check drops them
     wherever they appear.
2. **Move probabilities.**
   - Maia-3 sees the current position plus the 7 previous ones, exactly as the authors' UCI
     engine does in `--use-uci-history` mode.
   - A softmax over the **legal** moves gives the probability of every legal move. The
     model's raw logits put about 95% of their mass on illegal moves, so the mask matters.
   - All 21 candidate ratings (600–2600, step 100) go through one batched forward pass per
     position.
   - The first 10 plies and forced moves are skipped. Both players' moves are scored.
3. **Likelihood.**
   - `LL(R) = Σ log P(move played | position, history, rating R)`.
   - The estimate is the argmax, refined with a parabola through the peak.
   - The whole curve is kept and plotted.
4. **Two modes.**
   - (a) Maia is told the opponent's real rating. For Chess.com games that rating is first
     converted to the Lichess scale with a conversion fitted during validation (see below).
   - (b) Blind: the opponent's rating is set equal to the candidate rating, so no real
     ratings are used.
5. **Time trouble.** Every estimate is also computed without the moves made with under 30 s
   on your clock.
6. **Opponents.** The same estimate is run on your opponents' moves. They are many players
   with known ratings, so their pooled estimate against their real average is a built-in
   check on the method.
7. **Uncertainty.** 2,000 bootstrap resamples of whole games, not single moves, because
   moves within a game are correlated. Single-game estimates are labelled as noisy.
8. **Correction.** `raw = α + β × rating` is fitted in validation (see below), and the
   report shows `(raw − α) / β`, on the pool's own rating scale. The form of the correction
   is chosen per pool (see "How the report bridges them").
9. **Strength over time** (`mstrength/temporal.py`).
   - **Smoothed trajectory.** Your strength may drift between games as a random walk. Each
     game's likelihood curve is evidence about that game. Exact inference on a 5-point
     rating grid (forward filtering, backward smoothing) gives a smoothed strength and an
     80% band for every game, plus a **current form** estimate at your latest game.
   - **Tempering.** Moves within one game are correlated, so each game's likelihood is
     tempered by a factor τ. τ is measured on the validation players so that model-based
     uncertainty matches the game-level bootstrap.
   - **How much drift.** The drift size is not fixed in advance. Candidates, including
     zero ("you never changed"), are weighted by how well each predicted every game from
     the earlier ones (marginal likelihood, 50% prior on no change). The Bayes factor of
     drift vs no drift is the evidence that your strength changed at all.
   - **Trend.** A straight line through your strength over the games, fitted by maximum
     likelihood. Its 80% range comes from resampling whole games, each keeping its place in
     time, and refitting. The smoothed line trails steady trends, so this line measures how
     fast you are changing.
   - **Any stretch.** In the report you can select a stretch of games (or the last
     10/25/50). It is estimated on its own and compared with the remaining games, with
     ranges from resampling whole games.
   - **Validation.** On held-out players `validate.py` checks:
     - how often "second half vs first half" ranges contain the real rating change;
     - how often the model claims a change for players whose ratings barely moved;
     - whether the trend range covers a known, artificially added change, and how often
       it detects it.
   - Validation players have only 20 games each, so these checks are at that sample size.
     At 20 games the 80% ranges come out somewhat narrow (they cover the truth about 70–80%
     of the time), and a 200-point change is usually too small to detect. A report on 100
     games has much narrower ranges.
10. **Win probability lost per move.**
   - Formula (Lichess's): `50 + 50·(2/(1+e^(−0.00368208·cp)) − 1)`, cp clamped to ±1000.
   - Evals come from Lichess's server analysis where it exists, and from local Stockfish
     otherwise.
   - Each move that drops the mover's win chance by 5, 10 or 15+ points counts as an
     inaccuracy, mistake or blunder, the cut-offs Lichess's analysis uses.
   - Results are per 100 moves, split by game phase (Lichess's phase rules, ported for
     games without them) and by time left on the mover's clock, for you and for your
     opponents in the same games.

### Rating scales

**What Maia knows.**
- The Maia-3 model card says training used Lichess games from **January 2023 to July 2025**.
- The model is conditioned on players' Lichess ratings.
- The released checkpoints have **no time-control or clock input** (`include_time_info=False`).

**What that means for the raw estimate.** It sits on a single blended Lichess-like scale,
whatever the platform or speed.

**Your ratings use six different scales.**
- Lichess and Chess.com ratings are separate systems. At club level, Chess.com numbers run
  several hundred points lower.
- Bullet, blitz and rapid pools differ within each site.

**How the report bridges them.** Validation fits `raw = α + β × rating` per platform × speed
pool, trying four forms:
- none (`α = 0, β = 1`): Maia's own scale;
- a fixed offset (`β = 1`);
- a line for the pool;
- a line whose slope is shared by the site's three pools.

Each pool uses the form with the lowest leave-one-out error on the fit group (group A); the
test group plays no part in the choice. So every corrected number is in that pool's own
rating points.

Why not one form everywhere: without a clock input, Maia squeezes bullet players into a
narrow band, so a bullet slope is much flatter than a rapid one. A slope shared across a
site's speeds was pulled flat by bullet and roughly tripled the error for Lichess rapid. For
Lichess, Maia's own scale usually fits best, as you would expect from a model trained on
Lichess ratings.

### Correctness checks (`tests/test_maia.py`)

- Every legal move maps to a unique vocabulary entry. This covers castling, en passant and
  under-promotion, for both colours.
- Probabilities over legal moves sum to 1 (max error 2e-7).
- Castling is Maia's top move in the Ruy Lopez: 53% for White and 46% for Black.
- Queen promotion gets 96% for both colours.
- A forking knight under-promotion rises from 10% at 800 to 37% at 2400.
- A position and its colour-mirror give identical probabilities.
- On real games, the authors' history encoding fits played moves better than no history.

## Validation (`validate.py`)

Validation is a one-off, on-demand job. It produces the correction and the measured errors
the dashboard uses (`data/calibration.json`, `data/validation.json`) and is **not** part of
the daily update. Re-run it when:
- you change the Maia model or the way moves are scored;
- you change the correction or the error measurement in `validate.py`;
- the sites' rating pools may have drifted, say once a year.

Run it on any machine with the install above (your own computer or a cloud session); it
needs about 3 hours of CPU on 4 cores and a network connection. Then commit the results;
the push triggers a rebuild of the dashboard with them:

```bash
python validate.py all --lichess LICHESS_NAME --chesscom CHESSCOM_NAME
git add data/calibration.json data/validation.json data/validation/
git commit -m "Refresh validation" && git push
```

The three steps can also be run separately:

```bash
python validate.py sample --lichess LICHESS_NAME --chesscom CHESSCOM_NAME   # ~200 players, 6 pools (~5 min, network only)
python validate.py score    # Maia on 20 games per player, both modes (~3 h on 4 cores)
python validate.py fit      # correction, conversion, held-out errors -> data/calibration.json, data/validation.json
```

**Players.**
- Sampled by snowball from your opponents (if you give your usernames, which also excludes
  you) and each site's leaderboards.
- Rating-binned so every part of the range is covered:
  - Lichess 600–2600;
  - Chess.com 400–2400.
- Lichess accounts closed for terms-of-service violations are dropped.

**Games.**
- Only games played from 1 August 2025 onward, after Maia-3's training window.
- The 20 most recent per player, scoring that player's moves only.

**Held-out design.**
- Within each pool, players are sorted by rating and alternately assigned to groups A
  and B.
- The correction and the Chess.com → Lichess conversion are fitted on **group A only**.
- Every error in the report is measured on **group B**.

**Chess.com → Lichess conversion.**
- From group A's blind-mode estimates: two players whose moves look the same to Maia are
  treated as equally strong.
- Used only as Maia's opponent-rating input for Chess.com games in mode (a).

**Reported per pool and mode.**
- The correction form chosen, with every form's leave-one-out error on group A.
- Mean and median absolute error, RMSE and bias.
- Correlation with the real rating.
- The error from **guessing group A's average rating** for everyone, with a paired
  bootstrap 95% interval. The report says plainly when the method is *not* clearly better
  than this guess.
- The same comparison restricted to players within ±300 of your rating, which is the
  harder question of telling nearby players apart. The page computes this in the
  browser, from the stored test points and your average rating in the chosen window.

**Expected error for you.** The test-set error is split into:
- a systematic part (how wrong the method is for a player even with infinite games);
- sampling noise.

The page combines the systematic part with your own bootstrap noise and shows it as an
80% range "with the method's error". It also rates each pool's reliability as good,
moderate or low:
- low if the method doesn't clearly beat guessing, if the combined error (one standard
  deviation) is 250 or more, or if there are fewer than 30 games;
- otherwise good below 150 and moderate below 250;
- one step lower when it doesn't clearly beat guessing for players near your rating (with
  at least 5 such test players);
- good drops to moderate when Maia also misjudges your opponents' known ratings.

`estimate.py` picks up `data/calibration.json` and `data/validation.json` automatically.
Without them every number is labelled **uncalibrated**.

### What is committed and what is computed

Only expensive, stable results are stored in the repository:
- `data/calibration.json` and `data/validation.json`, from about 2 hours of scoring;
- `data/validation/players.json`, the sampled players and games, needed to reproduce them.

Everything that is cheap to get or changes over time is fetched or computed when it is
needed, and cached under `data/cache/` (not committed):
- your games and ratings;
- Maia scores and engine evaluations;
- the correctness checks;
- the near-your-level comparison.

## Files

```
estimate.py                 command-line entry point
.github/workflows/update.yml  daily rebuild of the dashboard, published on GitHub Pages
validate.py                 sampling, scoring, correction fit and held-out error measurement
mstrength/lichess.py        Lichess download + cache
mstrength/chesscom.py       Chess.com download (monthly archives) + cache, converted to the same format
mstrength/maia.py           Maia-3 wrapper: full legal-move distribution, batched over ratings
mstrength/score.py          per-move log-probabilities at each rating, both modes, cached per game
mstrength/engine.py         Lichess evals / Stockfish -> win probability lost, game phase
mstrength/estimator.py      likelihood curves, game-level bootstrap, per-game estimates
mstrength/temporal.py       strength over time: smoothing, current form, trend, evidence of change
mstrength/report.py         builds the single-file HTML report from report_template.html
tests/test_maia.py          correctness checks
```
