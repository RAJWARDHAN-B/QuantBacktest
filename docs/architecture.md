# Architecture

The project is a historical daily-OHLCV research tool. It has two user-facing
entry points, a shared event-driven simulation core, and separate analysis
modules. The system does not connect to a broker or process live/tick data.

```mermaid
flowchart LR
    subgraph Inputs["Data sources"]
        CSV["Local OHLCV CSV"]
        Upload["Uploaded OHLCV CSV"]
        Yahoo["Yahoo Finance<br/>(daily history)"]
    end

    subgraph Interfaces["User interfaces"]
        CLI["CLI<br/>download / backtest / multi-backtest"]
        Dashboard["Streamlit dashboard<br/>(optional)"]
    end

    subgraph Ingestion["Data ingestion"]
        Data["data.py<br/>load / download / validate OHLCV"]
    end

    CSV --> Data
    Yahoo --> Data
    Upload --> Dashboard
    Data --> CLI
    Data --> Dashboard

    subgraph Core["Simulation core"]
        Single["backtest.py<br/>single-asset engine"]
        Multi["multi_asset.py<br/>shared-cash engine"]
        Events["events.py<br/>market, signal, order, fill"]
        Strategy["strategy.py<br/>Strategy protocol"]
        Mean["MeanReversionStrategy"]
        ML["MLSignalStrategy"]
        Sizing["Order sizing and execution<br/>costs / exposure limits"]
        Portfolio["portfolio.py<br/>cash, positions, equity"]
        Result["BacktestResult<br/>equity / trades / rejections"]

        Single --> Events
        Multi --> Events
        Events -->|"market bars"| Strategy
        Strategy --> Mean
        Strategy --> ML
        Mean -->|"signals"| Events
        ML -->|"signals"| Events
        Events -->|"orders and next-bar fills"| Sizing
        Sizing -->|"FillEvent"| Portfolio
        Portfolio --> Result
    end

    CLI --> Single
    CLI --> Multi
    Dashboard --> Single
    Dashboard --> Multi

    subgraph MLResearch["Optional ML workflow"]
        Features["features.py<br/>causal features and labels"]
        Models["models.py<br/>fit classifier and score"]
        Features --> Models
        Models -->|"FittedModel"| ML
        Data --> Features
    end

    subgraph Analysis["Analysis and research"]
        Performance["performance.py<br/>returns / drawdown / trade metrics"]
        Risk["risk.py<br/>VaR / stress / holdings risk"]
        MultiAnalysis["multi_asset.py<br/>correlation / exposure"]
        Research["research.py<br/>walk-forward / sensitivity"]
        Returns["returns.py<br/>buy-and-hold baseline"]
        Reports["Reports and records<br/>CSV / JSON / JSONL"]
    end

    Result --> Performance
    Result --> Risk
    Result --> MultiAnalysis
    Result --> Reports
    Single -. "repeated training and test runs" .-> Research
    Research --> Reports
    Data --> Returns
    Performance --> Dashboard
    MultiAnalysis --> Dashboard
    Returns --> Dashboard
    Risk --> Reports
```

## Runtime flow

1. The CLI or dashboard obtains OHLCV bars from a CSV, an upload, or Yahoo
   Finance. `data.py` validates the required columns and chronological index.
2. The selected engine streams bars as market events. A strategy reads the
   current and prior data and emits a signal; the engine turns it into an
   order without letting the strategy alter portfolio state.
3. Orders are sized and executed at the next bar's open, subject to configured
   cash, cost, share-size, and exposure assumptions. Fill events update the
   portfolio, which is marked to market into the equity curve.
4. The resulting equity, trade, and rejection ledgers feed performance,
   risk, multi-asset, and research analyses. The CLI writes reports; the
   dashboard presents interactive views.

`research.py` performs chronological walk-forward runs through the
single-asset engine. The ML path is an API-level strategy option: features and
training labels are built from historical data, a fitted model supplies
probabilities to `MLSignalStrategy`, and that strategy can be passed to either
engine. It is not a separate live execution path.
