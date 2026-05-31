# TradingAgents — Feasibility & Adaptation Notes

> Working notes prepared for evaluating whether to adapt **TauricResearch/TradingAgents**
> (this repo, currently at v0.2.3) and build applications on top of it.
> Covers (1) what the paper claims, (2) what the code actually does, (3) the gap
> between the two, and (4) a concrete adaptation roadmap with effort estimates.

---

## 1. The paper in one screen (arXiv 2412.20138, Xiao, Sun, Luo, Wang)

**Thesis.** Model a trading firm as a team of specialized LLM agents that pass
natural-language reports to each other, debate, and converge on a single trade
decision per ticker per day. The structure (division of labor + adversarial
debate + reflection) is the contribution, not a new model.

**Pipeline (5 sequential stages):**

1. **Analyst Team** (run in sequence, each can call data tools):
   - *Fundamentals* — financial statements, ratios, insider transactions.
   - *Sentiment* — social-media mood (paper: Reddit/X).
   - *News* — company + macro/world news.
   - *Technical (Market)* — picks a handful of indicators (MACD, RSI, Bollinger, SMAs…).
2. **Research Team** — a **Bull** vs **Bear** researcher debate for *N* rounds; a
   **Research Manager** judges and writes an investment plan.
3. **Trader** — turns the plan into a concrete BUY/HOLD/SELL proposal.
4. **Risk Management Team** — **Aggressive / Conservative / Neutral** debators argue
   over the trader's proposal for *N* rounds.
5. **Portfolio Manager** — final approve/adjust → final decision.

Plus a **Reflection/Memory** loop: after a trade's return is known, each agent
reflects on whether it was right and stores a lesson keyed to the market
situation, retrieved on similar future situations.

**Reported experiments / results** (from the paper; numbers vary slightly by
arXiv version):
- **Backbone:** OpenAI tiered stack — cheap model (`gpt-4o-mini`/`gpt-4o`) for
  retrieval/quick tasks, a reasoning model (`o1-preview`) for deep decisions.
- **Universe:** large-cap tech — AAPL, NVDA, MSFT, META, GOOGL (AMZN in appendix).
- **Window:** a multi-month 2024 backtest (≈Jan–Mar / Jun–Nov 2024 depending on version).
- **Baselines:** Buy-and-Hold, MACD, KDJ&RSI, ZMR (mean reversion), SMA.
- **Metrics:** Cumulative Return, Sharpe Ratio, Max Drawdown.
- **Headline numbers** (representative, AAPL): CR ≈ **26.6%** vs best baseline ≈ 2%;
  Sharpe ≈ **8.2** vs ≈ 1.6. GOOGL CR ≈ 24.4%, Sharpe ≈ 6.4. AMZN CR ≈ 23.2%, Sharpe ≈ 5.6.
  Consistently better risk-adjusted returns than every baseline on the tested names.

**Caveats to keep front-of-mind:** the eval is a short window, a tiny survivorship-prone
universe (mega-cap tech in a strong-trend year), and high-variance/non-deterministic
(LLM temperature, data quality). Treat the headline Sharpe figures as
"works in this setting," not as a robust live-trading edge. The repo itself ships
with a "research only, not financial advice" disclaimer.

---

## 2. What the *code* actually implements (this repo)

Stack: **Python ≥3.10, LangGraph** state machine, ~5.8k LOC. Clean, modular, readable.

**Orchestration** — `tradingagents/graph/`
- `trading_graph.py` — `TradingAgentsGraph` is the public entrypoint. `.propagate(ticker, date)`
  runs the graph once and returns `(final_state, signal)`.
- `setup.py` — builds the LangGraph: analysts (sequential, each with a tool node + a
  "msg clear" node) → Bull/Bear loop → Research Manager → Trader → Aggressive/Conservative/
  Neutral loop → Portfolio Manager → END.
- `conditional_logic.py` — loop counters: debate ends after `2 * max_debate_rounds`,
  risk ends after `3 * max_risk_discuss_rounds`.
- `propagation.py` (initial state), `reflection.py` (post-hoc reflection prompt),
  `signal_processing.py` (LLM extracts a single rating word from the final text).

**Agents** — `tradingagents/agents/` — each agent is a closure returning a node function.
The "secret sauce" is entirely in the **prompt strings** (well written, role-specific).
- Analysts: `market`, `social_media`, `news`, `fundamentals`.
- Researchers: `bull`, `bear`; Managers: `research_manager`, `portfolio_manager`.
- Risk: `aggressive`, `conservative`, `neutral`; plus `trader`.
- State passed via a `MessagesState` TypedDict (`agent_states.py`): per-analyst reports
  as strings, two debate sub-states (invest / risk).

**Memory** — `agents/utils/memory.py`
- `FinancialSituationMemory` uses **BM25 lexical retrieval** (rank-bm25), *not* vector
  embeddings. Pro: offline, no API/keys, provider-agnostic. Con: lexical only, no semantic
  match. Memories are **in-process and not persisted** — they vanish when the process exits
  unless you wire up storage yourself.

**LLM providers** — `tradingagents/llm_clients/`
- Factory supports **OpenAI, Anthropic, Google, xAI, OpenRouter, Ollama** (local).
  Per-provider "thinking/effort" controls. `deep_think_llm` vs `quick_think_llm` split
  mirrors the paper's tiered approach. Model catalog is current (GPT-5.4, Claude 4.6,
  Gemini 3.x, Grok 4.x families).

**Data layer** — `tradingagents/dataflows/`
- Two vendors behind a router with rate-limit fallback: **yfinance** (free, no key — default)
  and **Alpha Vantage** (key). Categories: core stock OHLCV, technical indicators (via
  `stockstats`), fundamentals (overview / balance sheet / cashflow / income), news + insider +
  global/macro news.
- Look-ahead-bias guards exist (recent commit `e111388`; news filtered by `pub_date ≤ curr_date`).

**CLI** — `cli/` — rich/typer interactive terminal app (`tradingagents` command): pick
ticker, date, analysts, provider, depth; live progress view of agents.

---

## 3. Paper-vs-code gaps (important for planning)

| Area | Paper | This repo | Impact |
|---|---|---|---|
| **Backtesting engine** | Multi-day simulated trading + P&L curve | **None.** `propagate()` returns ONE decision for ONE date. `backtrader` is a dependency but there is **no backtest runner / portfolio simulator** in the code. `reflect_and_remember(returns)` exists but you must compute and feed returns yourself. | **You build this.** Biggest missing piece for reproducing paper results or going live. |
| **Sentiment source** | Reddit / X social data | "Social" analyst just calls the **news** tool (yfinance). No real social feed. | Sentiment signal is weaker than paper; swap in a real source if you care. |
| **Memory** | Embedding similarity (orig. ChromaDB) | BM25, in-memory, **not persisted** | Fine for a run; add persistence for a learning system. |
| **Backbone** | `o1-preview` + `gpt-4o(-mini)` | Configurable, defaults to GPT-5.4 family | Results will differ from paper; cost/latency knob is yours. |
| **Rating scale** | BUY/HOLD/SELL | 5-tier: Buy/Overweight/Hold/Underweight/Sell | Minor; map as needed. |
| **Execution / broker** | Simulated exchange | None | No order routing; decision-only. |

---

## 4. Feasibility verdict

**Adapting this for personal/research use is highly feasible — it's one of the
cleaner agent codebases around.** Reasons:

- ✅ Modular LangGraph design; agents are isolated prompt+node functions — easy to add,
  remove, or re-prompt without touching orchestration.
- ✅ Provider-agnostic (incl. **free local Ollama** and free OpenRouter models) and
  **zero-cost data path** (yfinance, no API key). You can run end-to-end for the price of
  LLM tokens alone — or near-zero with local models.
- ✅ Pluggable data vendor router — adding a new data source = implement a function + register it.
- ✅ Importable as a package; `propagate()` is a clean single call to embed in your own app.

**Main caveats / costs:**

- ⚠️ **No backtester** — the headline reason people adopt it. You must build the
  loop-over-dates + position/P&L tracking + the `reflect_and_remember` feedback wiring.
- ⚠️ **Cost & latency** — a single `propagate()` fans out to ~10+ LLM calls (more with
  multi-round debates and tool-calling). Deep reasoning models make this slow and
  potentially expensive at scale. Budget accordingly; use the quick/deep split and
  cheaper models for fan-out.
- ⚠️ **Data realism** — yfinance is fine for prototyping but flaky/rate-limited and
  not point-in-time clean for serious backtests; sentiment is news-derived only.
- ⚠️ **Not investment advice / not battle-tested live** — short, narrow eval window.

---

## 5. Concrete adaptation roadmap (suggested)

**Tier 0 — Run it (hours)**
- `cp .env.example .env`, set one provider key (or configure Ollama for $0).
- `pip install .` → `tradingagents` CLI, or use the `main.py` snippet. Default data = yfinance.

**Tier 1 — Make it yours (days)**
- Re-prompt agents for your style/asset class (prompts are all inline in `agents/`).
- Adjust `max_debate_rounds` / `max_risk_discuss_rounds`, analyst selection, model tiers.
- Add/replace a data vendor in `dataflows/` + register in `interface.py` `VENDOR_METHODS`.

**Tier 2 — The missing backtester (the real work, ~1–2 weeks)**
- Write a driver: iterate trading dates, call `propagate(ticker, date)`, translate the
  5-tier rating into target positions, track cash/holdings/P&L, compute CR/Sharpe/MaxDD.
- Wire `reflect_and_remember(realized_return)` after each step to populate memory.
- **Persist memory** (swap BM25 in-mem for a stored index / vector DB) so learning carries
  across runs. Guard hard against look-ahead bias (the data layer helps but verify).

**Tier 3 — Productionize (weeks+)**
- Real social/sentiment + premium data feeds; caching layer (Redis is already a dep).
- Broker/paper-trading integration for execution; scheduling; monitoring/cost controls.
- Evaluation harness across a broad universe + multiple regimes before trusting anything.

---

## 6. Pointers (file map)

- Entry: `main.py`, `cli/main.py`, `tradingagents/graph/trading_graph.py`
- Graph wiring: `tradingagents/graph/setup.py`, `conditional_logic.py`
- Prompts/agents: `tradingagents/agents/**`
- Data: `tradingagents/dataflows/**` (router in `interface.py`)
- LLM providers: `tradingagents/llm_clients/**`
- Config: `tradingagents/default_config.py`, `.env.example`
- Memory/reflection: `agents/utils/memory.py`, `graph/reflection.py`
