# quant-research-skills

**Agent Skills for systematic trading research: procedures and tested helpers that make an AI assistant check the things that quietly invalidate backtests.**

[![tests](https://github.com/Theatharv31/quant-research-skills/actions/workflows/tests.yml/badge.svg)](https://github.com/Theatharv31/quant-research-skills/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
[![license](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

AI assistants are good at arithmetic and fast at writing backtests. They are much less reliable at the *framing* around the numbers:
- Which clock was each input really known at?
- How many variants were tried before this one?
- What would the market alone have earned over the same window?
- Were financing costs (borrow fees, roll, funding) charged, and with the right sign?

A wrong answer to any of these produces a result that is internally consistent, re-computes perfectly, and is wrong.

Each skill here writes down one of those checks as a procedure Claude follows, for any liquid market (equities, futures, FX or crypto), with a small deterministic helper where a calculation is involved. The helpers **refuse ambiguous input instead of guessing**. Naive timestamps are rejected, missing funding is reported as unknown rather than zero, and a benchmark's cost treatment must be stated.

## The skills

The skills follow a research workflow. **Data analysis** structures raw data into something you can model. **Validation** checks the result at each step from idea to live trading.

### Data analysis: from raw data to a sample you can model

| Skill | Decision it supports | Helper |
|---|---|---|
| [`single-product-bars`](skills/single-product-bars/SKILL.md) | Which clock should one product's trades be sampled on? (Time, tick, volume, dollar bars; tick, volume and dollar imbalance and runs bars; tick rule; session breaks; diagnostics comparing bar types) | `bars.py` |
| [`multi-product-series`](skills/multi-product-series/SKILL.md) | How do a basket, spread, index or expiring futures become one tradable series? (ETF trick with costs, PCA weights, futures roll) | `series.py` |
| [`bar-sampling-methods`](skills/bar-sampling-methods/SKILL.md) | Which bars should a model learn from? (Linspace and uniform downsampling; symmetric CUSUM filter with fixed or volatility-scaled threshold) | `sampling.py` |
| [`labeling-methods`](skills/labeling-methods/SKILL.md) | What should the model learn at each event? (Fixed horizon with constant or volatility-scaled threshold; triple barrier; learning side and size; meta-labeling and the quantamental way; trend scanning; dropping rare labels; precision, recall, F1, calibration and bet size of a meta-model) | `labels.py` |
| [`stationary-features`](skills/stationary-features/SKILL.md) | How little must a feature be differenced to be stationary, and how much memory survives? (Fractional differentiation: fixed-width window FFD and expanding window; minimum d by ADF, with a KPSS cross-check; correlation kept, data lost to the window, weight sum; d chosen on training data only) | `fracdiff.py` |
| [`ensemble-methods`](skills/ensemble-methods/SKILL.md) | Is the model's error bias, variance or noise, will an ensemble reduce it, and is its score real? (Bias, variance or noise against a constant forecast; bagging variance σ²(ρ + (1 − ρ)/N), majority-vote accuracy, max_samples from label uniqueness; members' spread, ambiguity and Breiman's strength from held-out predictions; out-of-bag vs. purged CV) | `ensemble.py` |
| [`purged-cross-validation`](skills/purged-cross-validation/SKILL.md) | Does the score come from the model, or from test information that leaked into training? (Shuffled, plain and purged k-fold, embargo, walk-forward and combinatorial purged CV, chosen by purpose; purged and embargoed splits from label start and end times; leakage audit of any existing split, e.g. scikit-learn KFold or TimeSeriesSplit) | `purged_cv.py` |
| [`feature-importance`](skills/feature-importance/SKILL.md) | Which features carry the model's out-of-sample skill, and which only look important? (MDI, MDA and SFI read together; substitutes and joint effects; random probes as the bar; orthogonal features by PCA with the weighted Kendall's tau check; correlation groups for clustered importance) | `importance.py` |
| [`hyperparameter-tuning`](skills/hyperparameter-tuning/SKILL.md) | Which hyper-parameters, judged by a score that matches how the model trades, and how good is the tuned model really? (grid and random search inside purged CV; log-uniform sampling; log loss vs accuracy vs F1 by bet sizing, with sample weights and a base-rate bar; the upward bias of the best CV score and nested CV) | `tuning.py` |
| [`bet-sizing`](skills/bet-sizing/SKILL.md) | How large should each position be, and how should it change as forecasts arrive and prices move? (sizes from probabilities, AFML's 2Φ(z) − 1 vs Kelly and fractional Kelly; calibration first; averaging active bets; discretisation; concurrency sizing by budget or mixture; dynamic positions with limit prices) | `bet_size.py` |
| [`backtest-pitfalls`](skills/backtest-pitfalls/SKILL.md) | Before anyone trusts this backtest, what could make it wrong, and which of those have been checked? (the seven sins and other errors of AFML ch. 11; backtesting is not a research tool; the six recommendations; a trial log with the best Sharpe ratio expected from N tries with no skill; PnL carried by a few periods or one instrument) | `pitfalls.py` |
| [`backtest-on-synthetic-data`](skills/backtest-on-synthetic-data/SKILL.md) | At what profit and what loss should a position be closed, without tuning the levels to one historical path? (AFML ch. 13: fit an Ornstein-Uhlenbeck process, simulate paths, score profit-taking and stop-loss pairs; the best pair, the best stop for a given target, the best target under a capped stop; a flat surface means no optimal rule) | `otr.py` |
| [`backtest-statistics`](skills/backtest-statistics/SKILL.md) | Which numbers describe a backtest honestly, and which matter for this strategy? (AFML ch. 14: bets, holding period, turnover, leverage; PnL and GIPS time-weighted return; drawdown, time under water and HHI concentration; fees and slippage per turnover; SR vs PSR vs DSR; F1 and log-loss for meta-labeling; attribution by risk class) | `backtest_stats.py` |

### Validation: from idea to live trading

| Skill | Decision it supports | Helper |
|---|---|---|
| [`point-in-time-audit`](skills/point-in-time-audit/SKILL.md) | Was every input, label and fitted step knowable at decision time? Which samples must be purged or embargoed? | `pit_check.py` |
| [`selection-bias-check`](skills/selection-bias-check/SKILL.md) | Does the winner survive the number of variants tried? (Holm, BH, Bonferroni, PSR, Deflated Sharpe, Minimum Track Record Length, PBO via CSCV, White's Reality Check, Romano-Wolf) | `selection.py` |
| [`edge-attribution`](skills/edge-attribution/SKILL.md) | Is the edge market direction, asset selection or alpha? Is a "neutral" book secretly long the market? (Same-window benchmark, clustered t, by side; book beta with Newey-West errors) | `attribution.py`, `book_beta.py` |
| [`perp-pnl-ledger`](skills/perp-pnl-ledger/SKILL.md) | What did each perp position make in price, fees and funding, including markets whose funding interval changed mid-sample? | `perp_ledger.py` |
| [`cost-and-turnover`](skills/cost-and-turnover/SKILL.md) | How much does the book trade, at what cost does the edge disappear, and does a no-trade buffer help? | `costs.py` |
| [`return-robustness`](skills/return-robustness/SKILL.md) | Does the result survive autocorrelation, removing its best year, and moving the rebalance clock? (Newey-West, Lo Sharpe, years, regimes, timing luck) | `robustness.py` |
| [`universe-and-data-audit`](skills/universe-and-data-audit/SKILL.md) | Could the backtest have traded these assets, and are the bars real? (Survivorship, listing windows, gaps, frozen feeds, bad prints) | `audit.py` |
| [`trade-ledger-profile`](skills/trade-ledger-profile/SKILL.md) | Does the ledger trade the claimed horizon? Could every trade have been taken under slot limits? Is the P&L one outlier? | `ledger_profile.py` |
| [`discovery-funnel`](skills/discovery-funnel/SKILL.md) | Where does a signal search lose its candidates? Does an extra condition beat its parent rule? Is one Sharpe ratio really higher than another (Ledoit-Wolf)? | `funnel.py` |
| [`signal-decay`](skills/signal-decay/SKILL.md) | How much predictive power is left after a realistic execution delay? (Rank IC by delay, ICIR, Newey-West t, half-life) | `decay.py` |
| [`live-vs-backtest`](skills/live-vs-backtest/SKILL.md) | Where does live trading lose money against the backtest? (Slippage, delay, missed and partial fills, by signal strength) | `reconcile.py` |
| [`claim-to-test`](skills/claim-to-test/SKILL.md) | How do you turn a paper or post into one pre-registered, falsifiable test? | test-card template |

## Use cases (with real helper output)

1. [A 08:00 UTC signal that uses the bar closing at 08:00](use-cases/01-point-in-time-audit.md): two features leak by 3 seconds, and one funding input is an exact tie.
2. [The best of 20 dip-buying rules](use-cases/02-selection-bias-check.md): six "significant" rules become one after Holm. The Deflated Sharpe is 0.66, beating the deflated hurdle would take about 31 years of data, PBO over a full noise search is 0.52, and of 30 variants only the one with a real edge survives Romano-Wolf.
3. ["Longs work, shorts don't"](use-cases/03-edge-attribution.md): against a same-window basket, the conclusion inverts. Part 2: a dollar-neutral book has a market beta of 0.26, and 62% of its return is beta.
4. [Three perp positions with a missing funding print](use-cases/04-perp-pnl-ledger.md): funding is reported as unknown, not zero. Part 2: a market switches to hourly funding mid-trade, and an 8h assumption understates funding 3.7×.
5. [A "6–72h" strategy that is really one trade](use-cases/05-trade-ledger-profile.md): the total turns negative without its best trade.
6. [Turning a social-media claim into a test card](use-cases/06-claim-to-test.md).
7. [A search that never finds a short](use-cases/07-discovery-funnel.md): every short dies at one scoring gate, and the extra condition lowers total P&L. Part 2: a Sharpe gain from 2.16 to 2.62 has p = 0.48.
8. [Sharpe 1.2 before costs](use-cases/08-cost-and-turnover.md): turnover is 411× a year, the breakeven is 7.7 bp, and a buffer helps but does not rescue it.
9. [Sharpe 2.2 over three years](use-cases/09-return-robustness.md): 79% of it is one year, and the reported rebalance hour is the best of six.
10. [A backtest built from today's listings](use-cases/10-universe-and-data-audit.md): two trades predate their asset's listing, delisted assets are missing, and the candles have an outage, a frozen feed and a bad print.
11. [Live is behind the backtest](use-cases/11-live-vs-backtest.md): slippage rises from 2.3 to 13.6 bp with signal strength, and missed fills carry 25% of backtest P&L.
12. [How much signal is left one day later?](use-cases/12-signal-decay.md): 79% of the IC survives a one-day delay. The estimated half-life is 1.7 days against a true 1.94.
13. [Which clock should these trades be sampled on?](use-cases/13-single-product-bars.md): dollar-bar returns are close to normal (Jarque-Bera 0.1) where 30-minute bars are not (22.6); the book's EWMA update of E[T] collapses, and imbalance bars with a fixed E[T] close 1.7× more often during one-sided buying.
14. [A basket, a rolled future and a hedged portfolio](use-cases/14-multi-product-series.md): raw futures prices overstate the return by 1.6 points at the rolls, the book's rebalance-cost formula charges 9× the turnover cost, and the smallest-component hedge needs leverage above 4.
15. [Learn from the bars where something happened](use-cases/15-bar-sampling-methods.md): a CUSUM filter finds all eight planted moves, with 25% of its events inside them against 5.3% for evenly spaced sampling.
16. [What should the model learn at each call?](use-cases/16-labeling-methods.md): a constant 2% threshold labels 90% of calm-regime calls as 0, triple-barrier labels match the planted direction 98% and 93% of the time, one analyst's calls are below break-even (hit rate 0.32, interval 0.22–0.45) while the other's are not yet distinguishable from it, and a meta-model raises precision but not F1.
17. [How little differencing does a price feature need?](use-cases/17-stationary-features.md): with the book's test settings the minimum d is 0.32 and keeps a 0.989 correlation with log prices, but the series has a unit root by construction; d* moves from 0.26 to 0.82 with the threshold and lag choice, and no d up to 1 passes both ADF and KPSS.
18. [A random forest that scores 64% on a target with nothing to find](use-cases/18-ensemble-methods.md): 40 bagged trees on overlapping labels of a random walk reach 64.5% out-of-bag accuracy; purged CV gives 50.2% and later labels 49.0%. Averaging cut the Brier score from 0.295 to 0.257, still worse than a constant forecast.
19. [Half of every training set overlaps the test set](use-cases/19-purged-cross-validation.md): with 863 event-based labels, shuffled 5-fold puts 51–55% of each training set in overlap with a test label, plain 5-fold leaks 14 labels at fold edges, and purged 5-fold with a 48-hour embargo costs at most 1.9% of a training set; `TimeSeriesSplit` is clean only from `gap=5`.
20. [Two features that look useless alone, and a random column that passes](use-cases/20-feature-importance.md): a feature pair with no effect alone (single-feature accuracy 0.48–0.51) lowers accuracy by 1.3–1.5 points when permuted, a random probe passes the 2-standard-error rule, and two near-copies split MDI 0.37 / 0.30.
21. [Accuracy and log loss pick different trees](use-cases/21-hyperparameter-tuning.md): with positions sized by probability, accuracy prefers depth 6 by 0.2 points while log loss prefers depth 10 by more than two standard errors, and fully grown trees lose a fifth of their log loss to confident misses.
22. [From meta-label probabilities to positions, and a limit price the book gets wrong](use-cases/22-bet-sizing.md): 240 signals sized by probability, averaging that cuts traded size by 39% but not the number of trades, and a short order whose limit price the book's Snippet 10.4 puts at −80.86 instead of 87.63.
23. [The best of 48 backtests, ten good days, and eight open problems](use-cases/23-backtest-pitfalls.md): a rule kept after 48 variants, 32 made after seeing results; its Sharpe ratio is below the best expected from 48 useless variants, its Deflated Sharpe Ratio is 0.23, and 13 of 1,260 days carry its profit.
24. [Walk-forward or CPCV? The best of 55 models is just as optimistic under both](use-cases/24-cpcv-vs-walk-forward.md): a simulation with a known truth, 200 repeats per scenario. With no signal, the winner looks like a Sharpe ratio of 0.55–0.59 under either method and earns 0.02–0.03 on new data; its 9 CPCV paths are all positive in 78% of repeats. PBO separates signal from noise on average (median 0.17 against 0.54). Code in [`experiments/`](experiments/) (needs numpy).
25. [Exit levels for a spread trade, from 25 past trades and no backtest of the rule](use-cases/25-backtest-on-synthetic-data.md): an O-U fit (half-life 8.2 steps) and 20,000 simulated paths give a profit target of 4σ and any wide stop; capping the stop at 4σ halves the Sharpe ratio, and the book's printed estimator puts the half-life at 1 step instead of 8.
26. [The full statistics of a dip-buying backtest, and the ones that change the verdict](use-cases/26-backtest-statistics.md): an annualised Sharpe ratio of 1.06 passes PSR (0.97) but not DSR after 40 trials (0.74); the largest drawdown has been open for 1.9 of 3 years, while execution costs are no threat (return on them 19).

All example data is synthetic and lives in [`examples/`](examples/). The large inputs are produced by the seeded generator [`examples/generate.py`](examples/generate.py).

## Install

Requires [Claude Code](https://code.claude.com/docs/en/overview) and Python 3.10+ (standard library only).

**As a plugin** (all 25 skills, updated with the repo). In Claude Code:

```text
/plugin marketplace add Theatharv31/quant-research-skills
/plugin install quant-research@quant-research-skills
```

On Claude Code 2.1.275 or later this is one step: `/plugin install quant-research --marketplace Theatharv31/quant-research-skills`. Skills from the plugin are named `quant-research:<skill>`, e.g. `/quant-research:edge-attribution`.

**Or copy the skills** (see the [Skills documentation](https://code.claude.com/docs/en/skills)):

```bash
git clone https://github.com/Theatharv31/quant-research-skills.git

# Personal install: available in every project
mkdir -p ~/.claude/skills
cp -r quant-research-skills/skills/* ~/.claude/skills/

# Or project install: commit with one repository
mkdir -p .claude/skills
cp -r quant-research-skills/skills/* .claude/skills/
```

Claude sees each skill's description and loads the full procedure only when a request matches it. To run one directly, start your message with its name (`/edge-attribution`, or `/quant-research:edge-attribution` with the plugin), followed by your request.

The helpers also work standalone:

```bash
python3 -I skills/selection-bias-check/scripts/selection.py < examples/selection-bias-check.json
```

## Design principles

- **One decision per skill.** Each skill answers one question that comes up at a specific moment, which makes it easy to trigger correctly.
- **Procedure in the skill, parameters in your project.** Skills contain methods, not your costs, universes or past results. That keeps one study's settings from silently becoming a rule for the next.
- **Market-agnostic.** Nothing assumes a venue, an asset class or 24/7 trading. Annualisation takes an explicit `periods_per_year` (for example 252 for weekday daily bars, 365 for markets open every day), bars can follow a session calendar, and asset names are whatever you pass. The examples are synthetic and use neutral names such as AAA and BBB.
- **Refuse rather than guess.** Ambiguous timestamps, unstated boundary rules and missing data raise an error or produce `unknown`.
- **Exact arithmetic where it matters.** Timestamps are handled as integer nanoseconds, never floats.
- **No hidden randomness.** Every helper is deterministic. PBO enumerates all splits instead of sampling them. The two places that draw random numbers (the Reality Check and Romano-Wolf bootstrap, and uniform downsampling) require an explicit seed, and the bootstrap reports its Monte Carlo error.
- **Every number is tested.** 306 unit tests check the helpers against values worked out by hand from the published formulas, or computed by the reference implementation (statsmodels, for the stationarity tests). See [`tests/`](tests/).

See [`docs/methodology.md`](docs/methodology.md) for the reasoning behind each check and the formulas used, and [`docs/reading-map.md`](docs/reading-map.md) for the books and papers behind each skill.

## Limits

- The helpers check **arithmetic and consistency** of what you give them. They cannot infer publication times, detect a lost trial history, or certify that a strategy is profitable.
- Skills improve the **process** an assistant follows. This repository makes no claim of measured accuracy gains. If you evaluate the skills against an unaided baseline, please share the results.
- Nothing here is investment advice, and none of it authorises live trading.

## Running the tests

```bash
python3 -I -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
