import ccxt
import pandas as pd

# --- PARAMETER FUTURES ---
SYMBOL = "BTC/USDT:USDT"
TIMEFRAME = "2h"
DAYS_TO_TEST = 2000
INITIAL_BALANCE = 1000.0
MARGIN_PCT = 0.01
LEVERAGE = 44
FEE_RATE = 0.0005
SLIPPAGE_RATE = 0.0002
MAINTENANCE_MARGIN_RATE = 0.005
LIQUIDATION_FEE_RATE = 0.005
MIN_NOTIONAL_USDT = 50.0
MIN_CONTRACTS = 0.001

# --- PARAMETER INDIKATOR & RISIKO ---
EMA_PERIOD = 200
RSI_PERIOD = 14
RSI_OVERSOLD = 35
RSI_OVERBOUGHT = 65
SR_LOOKBACK = 50
SR_TOLERANCE = 0.008

SL_PCT = 0.015
TP_PCT = 0.030


def make_exchange():
    return ccxt.binance({
        "timeout": 30000,
        "enableRateLimit": True,
        "options": {"defaultType": "future", "fetchMarkets": ["linear"]},
    })


def fetch_futures_history(symbol: str, timeframe: str, days: int) -> pd.DataFrame:
    exchange = make_exchange()
    tf_seconds = exchange.parse_timeframe(timeframe)
    buffer_ms = (EMA_PERIOD + SR_LOOKBACK + 50) * tf_seconds * 1000
    since = exchange.milliseconds() - (days * 24 * 60 * 60 * 1000) - buffer_ms
    all_ohlcv = []

    print(f"Mengunduh data historis Futures {symbol} ({timeframe}, {days} hari)...")
    while since < exchange.milliseconds():
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        since = ohlcv[-1][0] + 1

    df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df.drop_duplicates(subset="timestamp").reset_index(drop=True)


def fetch_funding_history(symbol: str, days: int) -> dict:
    exchange = make_exchange()
    since = exchange.milliseconds() - (days * 24 * 60 * 60 * 1000)
    interval_ms = 8 * 60 * 60 * 1000
    funding = {}

    print(f"Mengunduh data funding rate {symbol} ({days} hari)...")
    while since < exchange.milliseconds():
        rows = exchange.fetch_funding_rate_history(symbol, since=since, limit=1000)
        if not rows:
            break
        for row in rows:
            ts = round(row["timestamp"] / interval_ms) * interval_ms
            funding[ts] = row["fundingRate"]
        next_since = rows[-1]["timestamp"] + 1
        if next_since <= since:
            break
        since = next_since

    return dict(sorted(funding.items()))


def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def run_futures_backtest():
    df = fetch_futures_history(SYMBOL, TIMEFRAME, DAYS_TO_TEST)
    funding_rates = fetch_funding_history(SYMBOL, DAYS_TO_TEST)
    df["rsi"] = calculate_rsi(df, RSI_PERIOD)
    df["ema200"] = df["close"].ewm(span=EMA_PERIOD, adjust=False).mean()

    max_leverage = 1 / (MAINTENANCE_MARGIN_RATE + LIQUIDATION_FEE_RATE)
    leverage = min(LEVERAGE, max_leverage)
    if leverage < LEVERAGE:
        print(f"Leverage dibatasi {LEVERAGE}x -> {leverage:.1f}x (maintenance + fee likuidasi)")

    balance = INITIAL_BALANCE
    peak = balance
    max_drawdown = 0.0
    position = "NONE"
    entry_price = 0.0
    contracts = 0.0
    margin = 0.0
    liquidations = 0
    funding_total = 0.0
    bankrupt = False

    long_trades = []
    short_trades = []

    start_index = max(EMA_PERIOD, SR_LOOKBACK) + 1

    for i in range(start_index, len(df)):
        row = df.iloc[i]
        price = row["close"]
        high = row["high"]
        low = row["low"]
        rsi = row["rsi"]
        ema200 = row["ema200"]
        ts = int(row["timestamp"].value // 1_000_000)

        if ts in funding_rates:
            funding_cost = funding_rates[ts] * price * contracts
            if position == "SHORT":
                funding_cost = -funding_cost
            if position != "NONE":
                balance -= funding_cost
                funding_total += funding_cost

        if balance <= 0:
            bankrupt = True
            break

        past_window = df.iloc[i - SR_LOOKBACK : i]
        support = past_window["low"].min()
        resistance = past_window["high"].max()

        near_support = abs(price - support) / support <= SR_TOLERANCE
        near_resistance = abs(price - resistance) / resistance <= SR_TOLERANCE

        if position == "NONE":
            margin = balance * MARGIN_PCT
            notional = margin * leverage
            contracts = notional / price
            if notional >= MIN_NOTIONAL_USDT and contracts >= MIN_CONTRACTS:
                if price > ema200 and near_support and rsi <= RSI_OVERSOLD:
                    entry_price = price * (1 + SLIPPAGE_RATE)
                    contracts = notional / entry_price
                    balance -= notional * FEE_RATE
                    position = "LONG"

                elif price < ema200 and near_resistance and rsi >= RSI_OVERBOUGHT:
                    entry_price = price * (1 - SLIPPAGE_RATE)
                    contracts = notional / entry_price
                    balance -= notional * FEE_RATE
                    position = "SHORT"

        elif position == "LONG":
            liq_price = entry_price * (1 - 1 / leverage) / (1 - MAINTENANCE_MARGIN_RATE - LIQUIDATION_FEE_RATE)
            sl_price = entry_price * (1 - SL_PCT) * (1 - SLIPPAGE_RATE)
            tp_price = entry_price * (1 + TP_PCT) * (1 - SLIPPAGE_RATE)

            if low <= liq_price:
                exit_price = liq_price * (1 - SLIPPAGE_RATE)
                net_pnl = (exit_price - entry_price) * contracts - (exit_price * contracts) * FEE_RATE
                balance += net_pnl
                long_trades.append(net_pnl)
                liquidations += 1
                position = "NONE"

            elif low <= sl_price:
                net_pnl = (sl_price - entry_price) * contracts - (sl_price * contracts) * FEE_RATE
                balance += net_pnl
                long_trades.append(net_pnl)
                position = "NONE"

            elif high >= tp_price:
                net_pnl = (tp_price - entry_price) * contracts - (tp_price * contracts) * FEE_RATE
                balance += net_pnl
                long_trades.append(net_pnl)
                position = "NONE"

        elif position == "SHORT":
            liq_price = entry_price * (1 + 1 / leverage) / (1 + MAINTENANCE_MARGIN_RATE + LIQUIDATION_FEE_RATE)
            sl_price = entry_price * (1 + SL_PCT) * (1 + SLIPPAGE_RATE)
            tp_price = entry_price * (1 - TP_PCT) * (1 + SLIPPAGE_RATE)

            if high >= liq_price:
                exit_price = liq_price * (1 + SLIPPAGE_RATE)
                net_pnl = (entry_price - exit_price) * contracts - (exit_price * contracts) * FEE_RATE
                balance += net_pnl
                short_trades.append(net_pnl)
                liquidations += 1
                position = "NONE"

            elif high >= sl_price:
                net_pnl = (entry_price - sl_price) * contracts - (sl_price * contracts) * FEE_RATE
                balance += net_pnl
                short_trades.append(net_pnl)
                position = "NONE"

            elif low <= tp_price:
                net_pnl = (entry_price - tp_price) * contracts - (tp_price * contracts) * FEE_RATE
                balance += net_pnl
                short_trades.append(net_pnl)
                position = "NONE"

        peak = max(peak, balance)
        max_drawdown = max(max_drawdown, peak - balance)

    all_trades = long_trades + short_trades
    wins = [p for p in all_trades if p > 0]
    losses = [p for p in all_trades if p <= 0]

    win_rate = (len(wins) / len(all_trades) * 100) if all_trades else 0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    print("\n=== HASIL BACKTEST FUTURES (LIKUIDASI + FUNDING + SLIPPAGE) ===")
    print(f"Timeframe    : {TIMEFRAME} | Periode: {DAYS_TO_TEST} hari")
    print(f"Modal Awal   : ${INITIAL_BALANCE:.2f} (Margin {MARGIN_PCT * 100:.1f}% saldo @ Leverage {leverage:.1f}x)")
    print(f"Saldo Akhir  : ${balance:.2f} ({((balance - INITIAL_BALANCE) / INITIAL_BALANCE * 100):.2f}%)")
    print(f"Total Trade  : {len(all_trades)} | Win Rate: {win_rate:.2f}% | Profit Factor: {profit_factor:.2f}")
    print(f"Likuidasi    : {liquidations} | Funding: ${funding_total:.2f} | Max Drawdown: ${max_drawdown:.2f} ({max_drawdown / INITIAL_BALANCE * 100:.2f}%)")
    print(f"Profit LONG  : ${sum(long_trades):.2f} ({len(long_trades)} transaksi)")
    print(f"Profit SHORT : ${sum(short_trades):.2f} ({len(short_trades)} transaksi)")
    if bankrupt:
        print("STATUS       : BANGKRUT (saldo <= 0)")


if __name__ == "__main__":
    run_futures_backtest()
