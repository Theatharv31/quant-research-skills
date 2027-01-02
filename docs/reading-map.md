# Reading map

Which books and papers support each skill. This is a pointer for going deeper, not a summary of the books.

**Chapters** are given only where they were checked against the publisher's table of contents. Elsewhere the book is listed as relevant background without a chapter. Formulas the helpers implement are cited from the original papers in [`methodology.md`](methodology.md).

## By skill

| Skill | Books | Key papers |
|---|---|---|
| `single-product-bars` | López de Prado, *Advances in Financial Machine Learning*, ch. 2 (2.3 Bars: standard and information-driven bars; exercises) | Clark (1973); Mandelbrot & Taylor (1967); Ané & Geman (2000); Easley, López de Prado & O'Hara (2012); Lee & Ready (1991); Jarque & Bera (1987) |
| `multi-product-series` | López de Prado, *Advances in Financial Machine Learning*, ch. 2 (2.4 Dealing with Multi-Product Series: the ETF trick, PCA weights, single future roll) | Avellaneda & Lee (2010); Meucci (2009); Laloux, Cizeau, Bouchaud & Potters (1999) |
| `bar-sampling-methods` | López de Prado, *Advances in Financial Machine Learning*, ch. 2 (2.5 Sampling Features: sampling for reduction, event-based sampling) and ch. 3 (labelling) | Page (1954); Lam & Yam (1997) |
| `labeling-methods` | López de Prado, *Advances in Financial Machine Learning*, ch. 3 (3.2 fixed-time horizon, 3.3 dynamic thresholds, 3.4 triple barrier, 3.5 learning side and size, 3.6–3.7 meta-labeling, 3.8 the quantamental way, 3.9 dropping unnecessary labels), ch. 4 (sample weights), ch. 10 (bet sizing). López de Prado, *Machine Learning for Asset Managers*, ch. 5 (financial labels: trend scanning) | Joubert (2022); Meyer, Joubert & Alfeus (2022); Meyer, Barziy & Joubert (2023); Thumm, Barucca & Joubert (2023); Niculescu-Mizil & Caruana (2005); Platt (2000); Brier (1950); Wilson (1927) |
| `stationary-features` | López de Prado, *Advances in Financial Machine Learning*, ch. 5 (5.2 the stationarity vs. memory dilemma, 5.4 the method, 5.5 implementation: expanding window and fixed-width window fracdiff, 5.6 stationarity with maximum memory preservation, 5.7 conclusion), ch. 7 (cross-validation), ch. 8 (feature importance) | Hosking (1981); Dickey & Fuller (1979); Said & Dickey (1984); Schwert (1989); MacKinnon (1994, 2010); Kwiatkowski, Phillips, Schmidt & Shin (1992); Hobijn, Franses & Ooms (2004) |
| `ensemble-methods` | López de Prado, *Advances in Financial Machine Learning*, ch. 6 (6.2 the three sources of errors, 6.3 bootstrap aggregation, 6.4 random forest, 6.5 boosting, 6.6 bagging vs. boosting in finance, 6.7 bagging for scalability), ch. 4 (4.5 bagging classifiers and uniqueness, sequential bootstrap). Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., 7.3, 8.7–8.8, ch. 10, 15, 16 | Breiman (1996, bagging; 1996, stacked regressions; 2001); Bühlmann & Yu (2002); Freund & Schapire (1997); Friedman (2001, 2002); Geman, Bienenstock & Doursat (1992); Krogh & Vedelsby (1995); Wolpert (1992); Bates & Granger (1969); Timmermann (2006); Smith & Wallis (2009) |
| `purged-cross-validation` | López de Prado, *Advances in Financial Machine Learning*, ch. 7 (7.3 why k-fold CV fails in finance, 7.4 purged k-fold CV: purging, embargo, the PurgedKFold class, 7.5 bugs in sklearn's cross-validation), ch. 9 (9.2 grid search with purged k-fold, 9.4 scoring), ch. 12 (walk-forward, the cross-validation method, combinatorial purged cross-validation). Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., 5.10 | Stone (1974); Burman, Chow & Nolan (1994); Racine (2000); Bergmeir, Hyndman & Koo (2018); Varma & Simon (2006); Cawley & Talbot (2010); Bates, Hastie & Tibshirani (2024); Bailey, Borwein, López de Prado & Zhu (2017) |
| `feature-importance` | López de Prado, *Advances in Financial Machine Learning*, ch. 8 (8.2 the importance of feature importance, 8.3 MDI and MDA with substitution effects, 8.4 SFI and orthogonal features without them, 8.5 parallelized vs. stacked importance, 8.6 experiments with synthetic data). López de Prado, *Machine Learning for Asset Managers*, ch. 6 (feature importance analysis) | Breiman (2001); Louppe, Wehenkel, Sutera & Geurts (2013); Strobl, Boulesteix, Zeileis & Hothorn (2007); Strobl et al. (2008); Hooker, Mentch & Zhou (2021); Vigna (2015) |
| `hyperparameter-tuning` | López de Prado, *Advances in Financial Machine Learning*, ch. 9 (9.2 grid search CV with purged k-fold, 9.3 randomized search CV and 9.3.1 the log-uniform distribution, 9.4 scoring: F1 for meta-labelling, neg log loss rather than accuracy) | Bergstra & Bengio (2012); Varma & Simon (2006); Cawley & Talbot (2010); Gneiting & Raftery (2007); Hastie, Tibshirani & Friedman (2009), 7.10 |
| `bet-sizing` | López de Prado, *Advances in Financial Machine Learning*, ch. 10 (10.2 strategy-independent sizing: mixture of Gaussians, budget, meta-labelling; 10.3 sizes from predicted probabilities; 10.4 averaging active bets; 10.5 size discretization; 10.6 dynamic bet sizes and limit prices) | Kelly (1956); Thorp (2006); MacLean, Thorp & Ziemba (2010); López de Prado & Foreman (2014); Niculescu-Mizil & Caruana (2005) |
| `backtest-pitfalls` | López de Prado, *Advances in Financial Machine Learning*, ch. 11 (11.2 the flawless backtest and the seven sins; 11.3 a flawless backtest is probably wrong; 11.4 backtesting is not a research tool; 11.5 recommendations; 11.6 strategy selection by PBO) | Luo et al. (2014), via the book; Bailey, Borwein, López de Prado & Zhu (2014, 2017); Bailey & López de Prado (2014); Harvey, Liu & Zhu (2016) |
| `backtest-on-synthetic-data` | López de Prado, *Advances in Financial Machine Learning*, ch. 13 (13.3 the problem; 13.4 the O-U framework; 13.5 the algorithm and Snippets 13.1–13.2; 13.6 experimental results; 13.7 the OTR conjecture) | Carr & López de Prado (2014); Lipton & López de Prado (2020); Bailey & López de Prado (2015); Bertram (2010); Leung & Li (2015) |
| `backtest-statistics` | López de Prado, *Advances in Financial Machine Learning*, ch. 14 (14.3 general characteristics; 14.4 performance and the time-weighted return; 14.5 runs; 14.6 implementation shortfall; 14.7 SR, PSR, DSR; 14.8 classification scores; 14.9 attribution) | CFA Institute, GIPS 2020 for Firms; Bailey & López de Prado (2012, 2014); Lo (2002); López de Prado & Lewis (2019) |
| `point-in-time-audit` | López de Prado, *Advances in Financial Machine Learning*, ch. 7 (cross-validation in finance: purging, embargo). Chan, *Quantitative Trading* (look-ahead and data pitfalls) | |
| `selection-bias-check` | López de Prado, *Advances in Financial Machine Learning*, ch. 11 (dangers of backtesting), 12 (backtesting through cross-validation), 14 (backtest statistics). López de Prado, *Machine Learning for Asset Managers*. Aronson, *Evidence-Based Technical Analysis*, ch. 6 (data-mining bias) and ch. 8–9 (a case study testing thousands of rules). Pardo, *The Evaluation and Optimization of Trading Strategies* | Bailey & López de Prado (2012, 2014); Bailey, Borwein, López de Prado & Zhu (2017); Harvey, Liu & Zhu (2016); White (2000); Romano & Wolf (2005, 2016); Politis & Romano (1994) |
| `edge-attribution` | Grinold & Kahn, *Active Portfolio Management*. Ilmanen, *Expected Returns*. Narang, *Inside the Black Box* | Liu, Tsyvinski & Wu (2022); Cameron & Miller (2015); Newey & West (1987) |
| `perp-pnl-ledger` | Harris, *Trading and Exchanges* (market structure background) | He, Manela, Ross & von Wachter (2022); venue funding documentation |
| `cost-and-turnover` | Isichenko, *Quantitative Portfolio Management*, ch. 5 (trading costs and market elasticity). Carver, *Systematic Trading* (cost budgets, trading speed). Grinold & Kahn, *Active Portfolio Management*. Harris, *Trading and Exchanges*. Bouchaud, Bonart, Donier & Gould, *Trades, Quotes and Prices* (impact, for when linear costs are not enough) | Novy-Marx & Velikov (2016) |
| `trade-ledger-profile` | Davey, *Building Winning Algorithmic Trading Systems*. Carver, *Systematic Trading* | |
| `return-robustness` | López de Prado, *Advances in Financial Machine Learning*, ch. 11. Isichenko, *Quantitative Portfolio Management*, ch. 7 (simulation). Pardo, *The Evaluation and Optimization of Trading Strategies* | Lo (2002); Newey & West (1987); Hoffstein (2018), "Quantifying Timing Luck" |
| `universe-and-data-audit` | Chan, *Quantitative Trading* and *Algorithmic Trading* (survivorship and data errors). Jansen, *Machine Learning for Algorithmic Trading* (data pipelines) | Brown, Goetzmann, Ibbotson & Ross (1992); Elton, Gruber & Blake (1996) |
| `discovery-funnel` | Aronson, *Evidence-Based Technical Analysis*, ch. 6. López de Prado, *Machine Learning for Asset Managers* | Welch (1947); Ledoit & Wolf (2008) |
| `signal-decay` | Grinold & Kahn, *Active Portfolio Management*. Isichenko, *Quantitative Portfolio Management*, ch. 2 (forecasting) | Grinold (1989); Newey & West (1987) |
| `live-vs-backtest` | Harris, *Trading and Exchanges*. Isichenko, *Quantitative Portfolio Management*, ch. 5 | Perold (1988) |
| `claim-to-test` | Aronson, *Evidence-Based Technical Analysis* (the scientific method applied to trading rules). Chan, *Quantitative Trading* (evaluating published strategies) | Harvey, Liu & Zhu (2016) |

## Books

- D. Aronson (2006), *Evidence-Based Technical Analysis*, Wiley.
- J.-P. Bouchaud, J. Bonart, J. Donier, M. Gould (2018), *Trades, Quotes and Prices*, Cambridge University Press.
- R. Carver (2015), *Systematic Trading*, Harriman House.
- E. Chan (2008; 2nd ed. 2021), *Quantitative Trading*, Wiley.
- E. Chan (2013), *Algorithmic Trading: Winning Strategies and Their Rationale*, Wiley.
- K. Davey (2014), *Building Winning Algorithmic Trading Systems*, Wiley.
- R. Grinold, R. Kahn (2000), *Active Portfolio Management*, 2nd ed., McGraw-Hill.
- L. Harris (2003), *Trading and Exchanges*, Oxford University Press.
- A. Ilmanen (2011), *Expected Returns*, Wiley.
- M. Isichenko (2021), *Quantitative Portfolio Management*, Wiley.
- S. Jansen (2020), *Machine Learning for Algorithmic Trading*, 2nd ed., Packt.
- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley.
- M. López de Prado (2020), *Machine Learning for Asset Managers*, Cambridge University Press.
- R. Narang (2013), *Inside the Black Box*, 2nd ed., Wiley.
- R. Pardo (2008), *The Evaluation and Optimization of Trading Strategies*, 2nd ed., Wiley.

## Using books with an assistant

A skill should hold the **procedure** a book teaches: what to check, in what order, and what would falsify a claim. It should not hold the book's text. When adding a rule from a book:

1. Write it as a testable statement, with the chapter it came from.
2. Put it in the skill organised by **task** (e.g. robustness, costs), not by author.
3. Add a helper and a test if it involves a calculation.
4. Record how the rule held up on your own data. A rule from a book is a hypothesis until it has been checked on your market.
