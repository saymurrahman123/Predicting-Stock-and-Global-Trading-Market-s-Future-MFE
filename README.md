# Pre-Trade MFE Estimation for Smarter Take-Profits

<p align="center">
  <a href="https://www.kaggle.com/datasets/sheikhsaymur/forex-and-gold-mfemae-414-features-11y-and-5y"><img src="https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle dataset"></a>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/MetaTrader%204-MQL4-0d366b" alt="MetaTrader 4 / MQL4">
  <img src="https://img.shields.io/badge/Markets-EUR%2FUSD%20%7C%20XAU%2FUSD-eda100" alt="EUR/USD and XAU/USD">
</p>

Most trading models try to answer *"will the price go up or down?"* Once you're in a trade, though, you need to answer a different question: **"how far is this move likely to go, and where should I take profit?"**

That's what this project is about. The model looks at the market just before you enter a trade and estimates how far the price will run in your favour. That distance is called the **Maximum Favorable Excursion (MFE)**. You can then use the estimate as your take-profit, instead of a fixed target that ignores the market you're in.

---

## 💡 Why is this hard?

<p align="center"><img src="assets/mfe_concept.svg" alt="A fixed take-profit vs a take-profit set from the predicted MFE" width="90%"></p>

Missing in one direction costs much more than missing in the other:

- **Aim a little too low**, and you still bank most of the move. 👍
- **Aim a little too high**, and the price never reaches your target. A winning trade can turn around and close at the stop-loss. 👎

On top of that, most trades only move a little, while a few move a lot, and those few make most of the money. A normal model learns the common small moves well and the rare big ones badly. Markets also change over time, so a setting that worked last year may not work today.

---

## 🧠 Meet the model

It's built from three ideas:

| Part | What it does, in plain words |
|---|---|
| **Tertile** | Sorts trades into *small*, *medium* and *large* moves, so the model knows which kind of trade it's looking at |
| **Contrastive** | Learns to group trades that ended up behaving similarly, which gives the predictor a clearer picture to work from |
| **PPO** | A small reinforcement-learning helper that adjusts *how* the model learns during training, so the hard, rare trades get enough attention. It never trades itself. |

A few things I cared about:

- **Works with any strategy.** The model only needs the entry time, the stop-loss and the take-profit. It doesn't need to know *why* a strategy entered.
- **Uses price data only.** No order book and no paid data feeds, just the price history that comes with MetaTrader.
- **Light and fast.** It trains on an ordinary desktop CPU in under 40 minutes and makes a prediction in under 2.5 ms.

> 🔒 This is an ongoing quant-trading project, so the code and its fine-grained settings aren't shared here.

### How it works, step by step

<p align="center"><img src="assets/pipeline_full.png" alt="Full pipeline: A preprocess, B encoder and heads, C focal loss, D PPO controller, E select and test" width="100%"></p>

The picture above shows the whole pipeline in five blocks: **A** prepares the data, **B** learns the representation and makes the predictions, **C** decides which trades the model should focus on, **D** is the PPO controller that tunes C, and **E** picks the best version and runs the final test. In steps:

1. **Collect trades.** An Expert Advisor I wrote in MQL4 records the market picture from the 10 closed bars before every entry.
2. **Track the excursion.** Each trade is followed until it exits, and only then is its MFE written down.
3. **Split in time order.** The first 65% of trades are used for training, the next 15% for validation and the last 20% for testing. Nothing is shuffled, so the model never peeks at the future.
4. **Train the model** (the tertile and contrastive parts).
5. **Let PPO tune the training.** It uses feedback from the validation data only.
6. **Pick the best version.** It's chosen on both prediction error and drawdown, not error alone.
7. **Backtest once** on trades the model has never seen, using its prediction as the take-profit.

---

## 📊 The dataset (built by me)

<p align="center"><img src="assets/dataset.svg" alt="How the dataset was built" width="100%"></p>

**📦 Get it on Kaggle:** [Forex and Gold MFE/MAE: 414 features (11y & 5y)](https://www.kaggle.com/datasets/sheikhsaymur/forex-and-gold-mfemae-414-features-11y-and-5y)

I couldn't find a public dataset that records MFE for every trade, so I built one from scratch.

**🇪🇺 EUR/USD: 10,643 trades over 11+ years (2015 – 2026)**
I wrote a breakout Expert Advisor in MQL4 and backtested it in the MetaTrader 4 Strategy Tester. I tried risk-to-reward ratios from 1:1 to 1:3 and kept 1:2, which gave the best return. I started on the 1-minute chart, but MT4 could only model it at 25% quality, which wasn't good enough. So I moved to the 5-minute chart, which reached **90% modelling quality**, the best possible with standard broker data.

**🥇 XAU/USD (Gold): 2,124 trades over ~5 years (2021 – 2026)**
I wanted real trades from a strategy I didn't design myself. I went through **800+ signal providers** on SignalStart. Most of them hide or move their stop-loss and take-profit, which makes their trade logs useless for this kind of work. I found one provider with fixed, hard-coded levels. I then wrote a second EA that replays every one of their trades on MT4, synced to the broker's clock. 465 trades with modified stop-losses were removed.

**What's inside each row:** the market picture just before entry, taken from the 10 closed bars before the trade. That includes price history, Bollinger Bands, ADX, ATR, DI+/DI−, RSI, MACD, EMA slopes, linear-regression trend, and the session and time of day. Each row also stores the outcomes: MFE, MFEC, win/loss and risk points. The model uses **369** of these columns. Anything from after the entry is left out, so there's no look-ahead.

| | EUR/USD | XAU/USD |
|---|---|---|
| Where it came from | My own breakout EA, backtested on MT4 (M5) | A live signal provider, replayed with my EA |
| Period | Jan 2015 – Aug 2026 | Dec 2021 – Sep 2026 |
| Trades | 10,643 | 2,124 |
| Features used | 369 | 369 |

---

## 📈 Results

Every test starts with **$10,000** and risks **1% per trade**. The model's predicted MFE is used as the take-profit and compared with:

- the **original strategy** (same trades, fixed 1:2 take-profit), and
- **six other models**: Ridge regression, SVR, Random Forest, XGBoost, an attention LSTM and a DQN agent.

### 1. EUR/USD: the main test (2,129 unseen trades, no spread)

<p align="center"><img src="assets/results_eurusd.svg" alt="Out-of-sample ROI of every model on EUR/USD" width="100%"></p>

| Model | Error (MAE %) ↓ | Return | Profit factor | Sharpe | Max drawdown ↓ | Win rate |
|---|---|---|---|---|---|---|
| Original strategy | — | +0.74% | 1.000 | 0.007 | 53.89% | 33.68% |
| Ridge regression | 60.14 | +28.14% | 1.013 | 0.015 | 55.39% | 38.66% |
| SVR | 62.03 | +22.73% | 1.015 | 0.015 | 51.05% | 52.23% |
| Random Forest | **59.66** | +23.65% | 1.011 | 0.014 | 56.17% | 38.00% |
| XGBoost | 59.88 | +9.79% | 1.006 | 0.010 | 47.33% | 38.23% |
| LSTM (attention) | 61.47 | −15.44% | 0.990 | 0.001 | 56.11% | 39.03% |
| DQN | 74.26 | −75.21% | 0.890 | −0.044 | 76.32% | 51.24% |
| **Our model** | 60.16 | **+51.05%** | **1.023** | **0.021** | **46.59%** | 41.33% |

The four best models all have almost the same prediction error, within half a percentage point of each other. But when you actually trade with the predictions, our model pulls clearly ahead. It has the best return, profit factor and Sharpe ratio, and the smallest drawdown. It also had the best tertile classification of any model (macro-F1 0.361). The account ended at **$15,105**, against **$10,074** for the original strategy.

<p align="center"><img src="assets/eurusd_balance.png" alt="Account balance of every model over the EUR/USD test trades" width="100%"></p>

### 2. What happens when trading costs are added?

| Model | No spread | 1-point spread | 3-point spread |
|---|---|---|---|
| Original strategy | +0.74% | −24.09% | −56.93% |
| Ridge regression | +28.14% | −24.40% | −62.76% |
| SVR | +22.73% | −19.44% | −68.97% |
| Random Forest | +23.65% | −0.48% | −42.70% |
| XGBoost | +9.79% | −6.71% | −57.00% |
| LSTM (attention) | −15.44% | −39.55% | −64.85% |
| DQN | −75.21% | −81.58% | −90.26% |
| **Our model** | **+51.05%** | **+11.56%** | **−33.93%** |

At a 1-point spread, our model is the **only model that still makes money**. At 3 points every model loses, but it loses the least. It stays first on return, profit factor and Sharpe at every spread level. In practice, that means it needs a broker with a EUR/USD spread under 0.3 pips to stay profitable.

### 3. Does each part actually help? (ablation)

I built the model one piece at a time and tested it after each step:

| Step | What was added | Error (MAE %) | Return | Max drawdown |
|---|---|---|---|---|
| 0 | Original strategy | — | +0.74% | 53.89% |
| 1 | Contrastive learning | 69.07 | −5.98% | 37.52% |
| 2 | + dimensionality reduction | 67.50 | +23.13% | 33.12% |
| 3 | + tertile head | 63.37 | +11.22% | 53.22% |
| 4 | + fixed focal loss | **59.97** | −13.26% | 65.82% |
| 5 | **+ PPO controller (full model)** | 60.16 | **+51.05%** | 46.59% |

<p align="center"><img src="assets/ablation.png" alt="Return and drawdown at each ablation step" width="85%"></p>

The most interesting part is steps 4 and 5. Their error is almost identical (59.97% vs 60.16%), yet their returns are **64 points apart** (−13.26% vs +51.05%). The PPO controller didn't make the average error smaller. It made the model **overshoot less often**: fewer trades ran past their target and back into the stop-loss. Target hits went up from 35.9% to 41.0%. That's the big lesson from this project: **for take-profit placement, a low average error isn't enough. Which way you miss matters more.**

### 4. Multi-seed walk-forward test: is it just luck?

The results above come from one data split and one random seed. To check them, I re-ran the whole benchmark on **5 expanding walk-forward windows × 5 random seeds**, giving 25 runs per model. Each window tests on a fresh block of about 1,064 trades the model hasn't seen, and the five blocks together cover the last half of the data. The confidence intervals come from bootstrapping each run's trades 10,000 times.

<p align="center"><img src="assets/walkforward_ci.svg" alt="Mean ROI and 95% confidence interval for each model across 25 walk-forward runs" width="100%"></p>

| Model | Error (MAE %) | Average return [95% CI] | Profit factor | Max drawdown | Chance of losing money |
|---|---|---|---|---|---|
| Ridge regression | 60.76 ± 1.12 | +24.7% [−10.7, 102.9] | 1.023 | 34.89% | 42.5% |
| SVR | 63.31 ± 1.36 | +20.6% [−15.4, 102.8] | 1.014 | 42.21% | 43.1% |
| Random Forest | 59.99 ± 0.91 | +28.6% [−8.6, 113.7] | 1.030 | 34.85% | 40.8% |
| XGBoost | 60.05 ± 0.80 | +22.1% [−12.0, 99.6] | 1.026 | 33.15% | 43.5% |
| LSTM (attention) | 62.43 ± 1.40 | +26.1% [−7.5, 106.6] | 1.021 | 39.32% | 42.9% |
| DQN | 73.09 ± 4.13 | +3.8% [−11.6, 30.0] | 1.002 | 26.69% | 48.5% |
| **Our model** | 60.55 ± **0.66** | **+34.4%** [−4.0, 126.3] | **1.033** | 35.23% | **38.4%** |

Our model again has the highest average return and profit factor, the most stable error, and the lowest chance of ending in a loss. To be honest about it, though, every confidence interval still includes zero. So the ranking holds up, but the difference isn't statistically proven yet.

### 5. Gold (XAU/USD): a strategy I never designed

The model was retrained from scratch on the gold signal trades and tested on the last 425 of them:

| Spread | Strategy | Return | Profit factor | Sharpe | Max drawdown | Win rate |
|---|---|---|---|---|---|---|
| 0 pts | Original signals | +214.20% | 1.487 | 0.182 | 14.01% | 52.24% |
| 0 pts | **Our model** | **+238.65%** | **1.622** | **0.231** | **11.82%** | **57.41%** |
| 10 pts | Original signals | +207.41% | 1.478 | 0.179 | 14.03% | 52.24% |
| 10 pts | **Our model** | **+231.35%** | **1.610** | **0.227** | **11.82%** | **57.18%** |
| 20 pts | Original signals | +200.76% | 1.469 | 0.176 | 14.05% | 52.24% |
| 20 pts | **Our model** | **+214.73%** | **1.591** | **0.220** | **11.82%** | **56.94%** |

<p align="center"><img src="assets/xauusd_balance.png" alt="Account balance on the XAU/USD test trades at 0, 10 and 20 point spreads" width="100%"></p>

Without knowing anything about the provider's strategy, the model improved the return, profit factor, Sharpe ratio and drawdown at every spread. The account ended at **$33,865**, against **$31,420** for the original signals. Most of the gain came in the last ~110 trades, and the test set is small, so I see this as a promising case study rather than proof.

### The honest bits ⚠️

- The higher return comes with a large drawdown: **46.59%** on EUR/USD.
- The tested spreads are small (0.1 and 0.3 pips on EUR/USD), and commissions aren't included.
- The walk-forward confidence intervals are wide and include zero.
- This is a historical simulation. Live trading, especially around big news, can behave differently.

*This is a personal project for learning and experimenting. It is not financial advice.*

---

## 🛠️ Built with

`MQL4 / MetaTrader 4` for data collection and trade replay · `Python` · `PyTorch` · `pandas` · `scikit-learn` · `XGBoost`
