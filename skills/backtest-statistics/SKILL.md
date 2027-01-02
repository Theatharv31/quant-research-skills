---
name: backtest-statistics
description: Computes and explains the statistics a backtest report should carry, following AFML ch. 14 - general characteristics (bets, holding period, turnover, leverage, ratio of longs, correlation to the underlying), performance (PnL, time-weighted return as in GIPS, hit ratio), runs (HHI concentration of gains, losses and bets, drawdown and time under water), implementation shortfall (fees, slippage, return on execution costs), efficiency (Sharpe, information ratio, PSR, DSR), classification scores for meta-labeling (accuracy, precision, recall, F1, log-loss) and PnL attribution by risk class. Says which statistics suit which strategy, when to use SR vs PSR vs DSR and what each misses, what GIPS requires and why a backtest cannot be GIPS compliant, and fixes the book's snippets. Use whenever someone reports, reads, compares or asks which metrics to show for a backtest or track record, a Sharpe ratio, drawdowns, hit ratio, turnover, capacity, slippage, a meta-labeling classifier, or performance attribution.
---

# Backtest statistics

**Question this answers:** which numbers describe a backtest honestly, how is each computed, and which ones matter for this strategy?

The book (14.1): whatever backtesting method you use, "you need to report the results according to a series of statistics that investors will use to compare and judge your strategy against competitors". Some are part of the Global Investment Performance Standards (GIPS), "however a comprehensive analysis of performance requires metrics specific to the ML strategies under scrutiny". The statistics "should help us uncover potentially problematic aspects of the strategy, such as substantial asymmetric risks or low capacity" (14.2).

**Where it sits:** at the end of a backtest, once positions or returns exist. It assumes the backtest itself is sound: no leakage (`purged-cross-validation`), known trials (`selection-bias-check`) and the errors in `backtest-pitfalls` checked. Deeper tools for some of the statistics are in other skills, linked below.

**Terms used here:**
- **Bet:** a position from the moment it is opened until it is closed or flipped to the other side. Adding to a position stays the same bet. One bet can take many trades.
- **Target positions:** the units the strategy wants to hold, one value per time stamp.
- **High-water mark (HWM):** the highest value reached so far.
- **Per period / annualised:** a Sharpe ratio computed on daily returns is per day; multiplied by √252 it is annualised.
- **Trial:** one variant of the strategy that was backtested (different parameters, features, rules).

## 1. The seven types of statistics (AFML 14.3–14.9)

**General characteristics (14.3):** what the strategy does, before any judgement of how well.

| Statistic | Definition (book) | What it reveals |
|---|---|---|
| Time range | start and end dates | long enough to "include a comprehensive number of regimes"? |
| Average AUM | average dollar value managed; long and short positions counted as positive | the scale the results were earned at |
| Capacity | "the highest AUM that delivers a target risk-adjusted performance" | costs grow and turnover must fall as AUM grows |
| Leverage | average dollar position / average AUM | borrowing; its cost must be charged |
| Maximum dollar position | largest position | "we will prefer strategies that take maximum dollar positions close to the average AUM", so the result does not rely on extreme events |
| Ratio of longs | share of bets that are long | near 0.5 for a market-neutral long-short strategy; otherwise a position bias or an unrepresentative period |
| Frequency of bets | bets per year | "A trade count would overestimate the number of independent opportunities" |
| Average holding period | average days a bet is held (Snippet 14.2) | short holding periods may limit capacity |
| Annualised turnover | dollars traded per year / average annual AUM | high even with few bets if the position is constantly re-tuned |
| Correlation to underlying | correlation of strategy returns with the universe's | strongly positive or negative: "essentially holding or short-selling the investment universe, without adding much value" |

**Performance (14.4):** dollars and returns, no risk adjustment.
- **PnL:** the total, "including liquidation costs from the terminal position".
- **PnL from long positions:** for judging the bias of a long-short book.
- **Annualised rate of return:** time-weighted, including dividends, coupons and costs.
- **Hit ratio:** the fraction of bets with a positive PnL.
- **Average return from hits and from misses.**

**Runs (14.5):** returns are rarely IID; runs of same-sign returns "increase downside risk".
- **Concentration (HHI):** with weights w = r / Σr over the positive (or negative) bet returns,

  h = (Σw² − 1/n) / (1 − 1/n)

  h = 0 when all returns are equal, and 1 when one return is everything. It is computed for gains (h⁺), losses (h⁻), and for the number of bets per month. The ideal is a high Sharpe ratio, many bets, a high hit ratio, and low h⁺, h⁻ and monthly concentration.
- **Drawdown (DD):** the largest loss between two high-water marks.
- **Time under water (TuW):** the time from a high-water mark until the PnL exceeds it again. The book reports the 95th percentile of both.

**Implementation shortfall (14.6):** "Investment strategies often fail due to wrong assumptions regarding execution costs."
- Broker fees per turnover.
- Average slippage per turnover, against the mid-price when the order was sent.
- **Dollar performance per turnover:** "how much costlier the execution could become before the strategy breaks even".
- **Return on execution costs:** PnL / execution costs. It "should be a large multiple".

**Efficiency (14.7):** Sharpe ratio, annualised Sharpe ratio, information ratio, PSR and DSR. Each is compared in section 3.

**Classification scores (14.8):** for meta-labeling (ch. 3), they score the overlay model that decides which of the primary model's bets to take.
- Accuracy, precision, recall, F1 and negative log-loss.
- Accuracy misleads when one label dominates. F1 corrects it when negatives dominate; when positives dominate, switch the labels and score F1 again.
- Log-loss also weighs how confident each prediction was.
- Table 14.1 lists the four degenerate cases (all observed or all predicted the same). F1 is undefined in two of them, where scikit-learn prints a warning and returns 0.

**Attribution (14.9):** decompose the PnL by risk class (for a bond book: duration, credit, liquidity, sector, currency). Risk classes overlap, so the attributed PnLs don't add up to the total. The book's four steps for the categories within a class:
1. Split the universe so that each asset is in exactly one category of the class at each time.
2. Build one index per category with the portfolio's weights, rescaled to sum to one.
3. Build the same index with the universe's weights, rescaled.
4. Compute the statistics of each index and of its excess: the portfolio index minus the universe index.

This shows which categories the manager adds value in. For a signal's market, selection and alpha split trade by trade, see `edge-attribution`.

## 2. GIPS: what it is and what it means for a backtest

The **Global Investment Performance Standards** are CFA Institute's voluntary standards for how investment firms calculate and present performance to prospective clients. The book uses them for the time-weighted return (14.4.1). The current edition is GIPS 2020 for Firms, effective 1 January 2020.

**What GIPS requires for returns** (GIPS 2020 for Firms, quoted):
- **Time-weighted returns.** Firms "must present time-weighted returns unless certain criteria are met, in which case the firm may present money-weighted returns". Money-weighted returns are allowed only if the firm controls the external cash flows and the strategy is, for example, closed-end, fixed-life, fixed-commitment, or has significant illiquid investments.
- **Valuation:** portfolios must be valued "at least monthly", as of month end, and "on the date of all large cash flows".
- **Linking and cash flows:** "geometrically link periodic and sub-period returns". For cash flows that are not large, use returns "that adjust for daily-weighted external cash flows" if daily returns are not calculated (for example Modified Dietz). This is the 2005 rule the book quotes, carried into 2020.
- **Annualising:** "Returns for periods of less than one year must not be annualized."
- **A composite report must show:**
  - at least five years of annual returns, "building up to a minimum of 10 years";
  - benchmark returns;
  - whether returns are gross or net of fees;
  - the number of portfolios and the assets;
  - "a measure of internal dispersion";
  - "the three-year annualized ex post standard deviation (using monthly returns) of the composite and the benchmark".
- **Risk measures:** GIPS does not require a Sharpe ratio. It recommends relevant additional ex-post risk measures. If you show them, describe them and name the risk-free rate used.

**Why a backtest cannot be GIPS compliant:**
- "Compliance must be met on a firm-wide basis and cannot be met on a composite, pooled fund, or portfolio basis", let alone a strategy or a backtest.
- GIPS calls backtested, model, hypothetical and simulated results **theoretical performance**: performance "not derived from a portfolio or composite with actual assets invested in the strategy presented".
- "The firm must not link actual performance to historical theoretical performance."
- In a GIPS report, theoretical performance may appear only as supplemental information. It must be clearly labelled, with a description of the method and assumptions and whether fees and transaction costs were deducted.

**What this means in practice:**
- Calculate backtest returns the GIPS way: time-weighted, geometrically linked, not annualised under a year, and net of all costs.
- Label them as backtested.
- Never splice them onto a live track record.
- The `twrr` section of the helper computes the time-weighted return from valuations at each cash flow, plus the money-weighted return for contrast; `modified_dietz` computes the daily-weighted approximation.

## 3. SR, PSR, DSR: which to use, and what each misses

| | Sharpe ratio (SR) | Probabilistic Sharpe ratio (PSR) | Deflated Sharpe ratio (DSR) |
|---|---|---|---|
| Question | How much excess return per unit of volatility? | How likely is the true SR above a benchmark SR*, given this sample? | Same, where SR* is the best SR expected from N unskilled trials |
| Formula | μ / σ of excess returns | Z[(SR − SR*)√(T − 1) / √(1 − γ₃SR + (γ₄ − 1)/4 · SR²)] | PSR with SR* = √V · ((1 − γ) Z⁻¹[1 − 1/N] + γ Z⁻¹[1 − 1/(Ne)]) |
| Inputs | returns | returns, SR* (default 0) | returns, N independent trials, V = variance of the trials' SRs |
| Corrects for | nothing | short track record, skewness, fat tails | the same, plus selection among many trials |
| Pass mark | none | > 0.95 for 5% significance (14.7.4) | > 0.95 (14.7.4) |
| Use it for | comparing strategies already known to be real; sizing | a single strategy that was not selected from many; a live track record | any backtest chosen as the best of several; every research result |
| Weakness | "the true SR value cannot be known for certain" (14.7.1). Annualising by √a assumes IID returns (14.7.4): Lo (2002) found annual Sharpe ratios "overstated by as much as 65 percent" under serial correlation. It rewards negatively skewed strategies. | Its derivation does "not explicitly address the case of serially-conditioned processes" (Bailey & López de Prado, 2012). Skewness and kurtosis estimates are noisy in short samples. It ignores the trials behind the result. | Needs N and V, which are rarely recorded. Counting correlated trials as independent overstates SR* (Bailey & López de Prado, 2014); estimate the effective N by clustering the trials (López de Prado & Lewis, 2019). Serial correlation is still not handled. |

**How to use them together:**
1. Report the SR per period and annualised, with the number of observations.
2. Report PSR against 0, or against the Sharpe ratio the strategy must beat.
3. If the strategy was chosen among trials, and it almost always was, report DSR with the N and V used. This is Marcos' third law of backtesting (Snippet 14.5): "Every backtest result must be reported in conjunction with all the trials involved in its production."
4. If N is uncertain, report DSR for a range of N (`selection-bias-check`).
5. If returns are autocorrelated, also report Lo's adjusted Sharpe ratio (`return-robustness`). PSR and DSR don't fix serial correlation.

**Also in 14.7:**
- The **information ratio** is the Sharpe ratio of returns in excess of a benchmark: "the annualized ratio between the average excess return and the tracking error". Use it when the mandate is to beat a benchmark.
- The **Minimum Track Record Length** (Bailey & López de Prado, 2012) is the number of observations needed for PSR to reach 0.95 (`min_track_record_length`). If the track record is shorter, say so; it isn't proof that there is no skill.

Units matter: every term is per period. V is the variance of per-period Sharpe ratios. If the trials' Sharpe ratios are annualised, divide V by the periods per year before use.

## 4. Which statistics matter for which strategy

This is our guidance, built on the book's remarks (quoted in section 1). Every report carries the time range, PnL net of costs, annualised Sharpe ratio, PSR, DSR with its trials, the 95th-percentile drawdown and time under water, and the number of bets.

| Strategy | Lead with | Watch for |
|---|---|---|
| High-frequency, market making | capacity, holding period, return on execution costs, dollar performance per turnover, bets per year | a high Sharpe ratio that vanishes with slightly worse fills; capacity limited by short holding periods (exercise 14.1) |
| Market-neutral long-short | ratio of longs, PnL from longs, correlation to the underlying, information ratio | a "neutral" book that is long the market (`edge-attribution`) |
| Directional, trend-following | DD and TuW percentiles, h⁺ (gains from a few trends), hit ratio with average hit and miss | a low hit ratio is normal; long times under water test investors |
| Mean reversion, carry, option selling | h⁻, skewness, PSR, the 95th-percentile drawdown | steady small gains and rare large losses: the Sharpe ratio flatters them, PSR doesn't |
| Meta-labeled ML strategies | precision, recall, F1, negative log-loss of the overlay, against the base rate | accuracy on imbalanced labels; degenerate cases (Table 14.1) |
| Benchmarked, long-only | information ratio, tracking error, attribution by risk class, GIPS time-weighted return | beating the benchmark by holding a different risk, not by skill |
| Low-frequency, few bets | number of bets, minimum track record length, monthly concentration of bets | a few bets carrying the result; a period too short for its regimes |
| Leveraged books | leverage, maximum position to capital, funding costs | results that depend on borrowing at no cost |

## 5. The helper

Standard library only. Run it from this skill's directory; don't read the code (if you need the full schema, read only the docstring at the top of `scripts/backtest_stats.py`):

```bash
python3 -I scripts/backtest_stats.py < report.json
```

Give any of the sections; each is computed on its own. On bad input it prints `{"error": "..."}` to stderr and exits 2; unknown keys are refused. Read the message, fix the input, rerun.

| Section | Input | Gives |
|---|---|---|
| `positions` | times, target positions, prices, optional capital and cost per unit | bets (Snippet 14.1, corrected), bets per year, ratio of longs, holding period (Snippet 14.2), average and max dollar position, leverage, turnover, PnL, PnL from longs, hit ratio, correlation to the underlying |
| `returns` | per-period returns, periods per year, optional times, benchmark, underlying, trials | annualised return, SR, annualised SR, skewness, kurtosis, PSR, DSR, MinTRL, information ratio, DD and TuW (max and 95th percentile, open episode) |
| `bets` | one return per bet, optional end times | hit ratio, average hit and miss, payoff ratio, h⁺, h⁻, HHI of bets per month |
| `execution` | fills (side, qty, price, mid, fee), or totals; PnL; capital | fees and slippage per turnover, dollar performance per turnover, return on execution costs |
| `classification` | labels, predictions, optional probabilities | confusion counts, accuracy, precision, recall, F1, F1 with the labels switched, negative log-loss against the base rate, degenerate cases |
| `attribution` | asset returns, portfolio and universe weights, risk classes | per category: contribution, portfolio index mean and Sharpe ratio, excess and information ratio |
| `twrr`, `modified_dietz` | valuations at each external cash flow, or start, end and dated flows | time-weighted return (annualised only for a year or more), money-weighted return, Modified Dietz |

**Conventions** (state them in the report):
- Sharpe ratios per period, sd with n − 1, non-excess kurtosis (3 for Normal).
- A "turnover" trades twice the capital: a full sale and a full purchase.
- Bet statistics should come from bet returns, not from daily returns full of flat days. The helper warns when more than 20% of returns are exactly zero.

## 6. The book's code and formulas on current libraries

Checked against the book's PDF, on pandas 3.0.2 and numpy 2.1.3:
- **Snippet 14.1 counts bets that don't exist.** `tPos.shift(1)` is NaN at the first time, and NaN ≠ 0, so a series that starts flat gets a "flattening" at its first time stamp. A series that ends flat gets its last time stamp added as a bet. For example, `[0, 1, 1, 0, 0]` is one bet and the snippet counts three. On 60 random position series, the count was wrong in 55. The helper counts only segments that hold a position.
- **Snippet 14.2** needs `range` for `xrange` (Python 2). With that change it matched the helper on all 60 series.
- **Snippet 14.3:** `pd.TimeGrouper` no longer exists, and pandas 3 refuses `freq='M'`. Use `pd.Grouper(freq='ME')`, which counts empty months as 0.
  - The snippet returns NaN for 2 or fewer returns, while the text defines h for more than one; the helper follows the text.
  - The text calls the monthly one "HHI index on time between bets", but the code measures bets per month.
- **Snippet 14.4 overstates time under water.** It measures from one high-water mark that was followed by a drawdown to the next such mark, not to the recovery. It also drops the last recovered episode.
  - A wealth path that fell, recovered in 3 days, rose for 3 more, then fell and recovered in 3 days gives the snippet's single value of 6 days. The two episodes were 3 days each.
  - On 60 random series the 95th percentile differed in 49.
  - `np.timedelta64(1, 'Y')` is refused by current pandas.
  - With `dollars=False` the input must be a wealth series, not returns as the text says.
  - The drawdown values themselves matched.
- **Annualised return (14.4.1)** is printed as R = φ^(−y) − 1. It is φ^(1/y) − 1.
- **The time-weighted return formula (14.4.1):**
  - Its PnL term uses the average traded price P̄ at t − 1, where its definitions and K use t.
  - K is the net market value, so for a dollar-neutral book it is near zero and the returns explode. Use the capital instead.
- **Exercises:**
  - 14.5 says "Following on exercise 1" and 14.6 "from 2.b": they mean exercise 4 and 5.b.
  - Exercise 14.4's standard deviation of 0.079% against a mean of 3.6% gives a monthly SR of 45.6. With 7.9% the numbers behave as the exercises seem to intend (section 7). We found no errata list.
- **DSR units:** exercise 14.7 gives an annualised SR with a variance of trial Sharpe ratios of 0.5, without saying whether that variance is annual or per day. The answer changes completely (section 7).

## 7. Exercises 14.1–14.7: our answers

- **14.1, high turnover, leverage and number of bets, short holding period, low return on execution costs, high Sharpe ratio.** Capacity is likely small: short holding periods and thin margins over costs mean more AUM raises costs faster than returns. This looks like high-frequency market making or statistical arbitrage.
- **14.2–14.3:** run the helper's `returns` and `bets` sections on the series (and `underlying` for 14.3.b). Exercise 14.3 is a strategy that switches between long and short one contract each year. Its correlation to the underlying is high within each year, with a sign that flips between years, so the full-sample correlation can be near zero although the strategy only ever holds or shorts the underlying.
- **14.4–14.6:**

  | | SR monthly | SR annualised | PSR, T = 24, normal | PSR, T = 24, skew −2.448, kurt 10.164 | PSR, T = 36, skewed |
  |---|---:|---:|---:|---:|---:|
  | sd 0.079% as printed | 45.57 | 157.86 | 1.000 | 0.999 | 1.000 |
  | sd 7.9% | 0.456 | 1.58 | 0.981 | **0.913** | **0.953** |

  With 7.9%, negative skew and fat tails push PSR below 0.95 on 2 years, and a third year brings it back above. That is the lesson of PSR.
- **14.7, annualised SR 2.5 on 5 years of daily returns, skew −3, kurtosis 10.**
  - The daily SR is 2.5 / √252 = 0.157, and PSR = 0.99999.
  - With 100 trials and V = 0.5 read as the variance of annualised Sharpe ratios (0.5/252 per day): SR* = 1.79 annualised, and **DSR = 0.90**, which is not significant.
  - Read as a per-day variance, SR* would be 28 annualised and DSR = 0: always check the units.

## 8. Workflow (copy this checklist)

```text
- [ ] Trials recorded (N, variance of their Sharpe ratios); leakage and pitfalls checked (other skills)
- [ ] positions: bets, holding period, ratio of longs, leverage, turnover, max position, correlation to underlying
- [ ] returns: net of all costs; annualised return, SR per period and annualised, PSR, DSR with N and V, MinTRL
- [ ] returns: 95th-percentile drawdown and time under water; open drawdown
- [ ] bets: hit ratio, average hit and miss, concentration of gains, losses and bets per month
- [ ] execution: fees and slippage per turnover, return on execution costs (a large multiple?)
- [ ] classification (meta-labeling): F1 and log-loss against the base rate, degenerate cases
- [ ] attribution by risk class, if the book holds many assets
- [ ] Returns time-weighted and labelled as backtested (theoretical) performance; never linked to live results
- [ ] Statistics chosen for the strategy type (section 4); report (section 9)
```

## 9. Report

- the time range, the capital, the costs assumed, and the number of bets;
- the general characteristics that matter for the strategy type (section 4);
- PnL and annualised return net of costs; hit ratio with average hit and miss;
- annualised Sharpe ratio, PSR, and DSR with the N and V used, or a range of N;
- the 95th-percentile and maximum drawdown and time under water, and any open drawdown;
- the concentration of gains, losses and bets over time;
- fees, slippage and return on execution costs;
- classification scores for a meta-labeling overlay;
- that the results are backtested (theoretical) performance, calculated time-weighted.

## References

- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley, ch. 14 "Backtest Statistics": 14.1 Motivation; 14.2 Types of Backtest Statistics; 14.3 General Characteristics (Snippets 14.1–14.2); 14.4 Performance (14.4.1 Time-Weighted Rate of Return); 14.5 Runs (14.5.1 Returns Concentration; 14.5.2 Drawdown and Time under Water; 14.5.3 Runs Statistics; Snippets 14.3–14.4); 14.6 Implementation Shortfall; 14.7 Efficiency (14.7.1 SR; 14.7.2 PSR; 14.7.3 DSR; Snippet 14.5; 14.7.4 Efficiency Statistics); 14.8 Classification Scores (Table 14.1); 14.9 Attribution; exercises 14.1–14.7. Also ch. 3 (meta-labeling) and ch. 9 (negative log-loss).
- CFA Institute, *Global Investment Performance Standards (GIPS) for Firms*, 2020 edition, effective 1 January 2020. gipsstandards.org. The book cites the 2010 edition (CFA Institute, 2010).
- D. H. Bailey, M. López de Prado (2012), "The Sharpe Ratio Efficient Frontier", *Journal of Risk* 15(2), 3–44: PSR and Minimum Track Record Length.
- D. H. Bailey, M. López de Prado (2014), "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality", *Journal of Portfolio Management* 40(5), 94–107.
- A. W. Lo (2002), "The Statistics of Sharpe Ratios", *Financial Analysts Journal* 58(4), 36–52.
- M. López de Prado, M. J. Lewis (2019), "Detection of False Investment Strategies Using Unsupervised Learning Methods", *Quantitative Finance* 19(9), 1555–1565.

Further reading (background, not cited above):

- W. F. Sharpe (1994), "The Sharpe Ratio", *Journal of Portfolio Management* 21(1), 49–58: defined on a "differential return" against a benchmark; "not independent of the time period over which it is measured".
- T. H. Goodwin (1998), "The Information Ratio", *Financial Analysts Journal* 54(4), 34–43.
- E. Mertens (2002), "Variance of the IID Estimator in Lo (2002)", working paper, University of Basel (the variance behind PSR).
- Barra (1998), *Risk Model Handbook: U.S. Equities*; Y. Zhang, S. Rachev (2004), "Risk Attribution and Portfolio Performance Measurement: An Overview", working paper (cited in the chapter for factor attribution).
