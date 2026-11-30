import ccxt
import pandas as pd

# --- PARAMETER STRATEGI (Samakan dengan crypto_bot.py) ---
SYMBOL = "BTC/USDT"
TIMEFRAME = "4h"
DAYS_TO_TEST = 1000
INITIAL_BALANCE = 1000.0
TRADE_AMOUNT_USDT = 50.0
FEE_RATE = 0.001  # Biaya transaksi Binance Spot 0.1%

RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70
SR_LOOKBACK = 50
SR_TOLERANCE = 0.005


def fetch_historical_data(
    symbol: str, timeframe: str, days: int
) -> pd.DataFrame:
  exchange = ccxt.binance({
      "timeout": 30000,
      "options": {
          "defaultType": "spot",
          "fetchMarkets": ["spot"],  # Cegah ccxt menghubungi fapi/dapi
      },
      "urls": {
          "api": {
              "public": "https://data-api.binance.vision/api/v3",
          }
      },
  })
  since = exchange.milliseconds() - (days * 24 * 60 * 60 * 1000)
  all_ohlcv = []

  print(f"Mengunduh data historis {symbol} ({days} hari terakhir)...")
  while since < exchange.milliseconds():
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
    if not ohlcv:
      break
    all_ohlcv.extend(ohlcv)
    since = ohlcv[-1][0] + 1

  df = pd.DataFrame(
      all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
  )
  df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
  return df.drop_duplicates(subset="timestamp").reset_index(drop=True)

  
def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def run_backtest():
    df = fetch_historical_data(SYMBOL, TIMEFRAME, DAYS_TO_TEST)
    df["rsi"] = calculate_rsi(df, RSI_PERIOD)

    balance = INITIAL_BALANCE
    in_position = False
    entry_price = 0.0
    coin_amount = 0.0
    trades = []

    for i in range(SR_LOOKBACK + 1, len(df)):
        row = df.iloc[i]
        current_price = row["close"]
        current_rsi = row["rsi"]

        # Hitung Support & Resistance dari N candle sebelumnya
        past_window = df.iloc[i - SR_LOOKBACK : i]
        support = past_window["low"].min()
        resistance = past_window["high"].max()

        near_support = abs(current_price - support) / support <= SR_TOLERANCE
        near_resistance = abs(current_price - resistance) / resistance <= SR_TOLERANCE

        # Logika BUY
        if not in_position:
            if near_support and current_rsi <= RSI_OVERSOLD and balance >= TRADE_AMOUNT_USDT:
                fee = TRADE_AMOUNT_USDT * FEE_RATE
                coin_amount = (TRADE_AMOUNT_USDT - fee) / current_price
                balance -= TRADE_AMOUNT_USDT
                entry_price = current_price
                in_position = True

        # Logika SELL
        elif in_position:
            stop_loss = current_price <= entry_price * 0.98
            take_profit = near_resistance or (current_rsi >= RSI_OVERBOUGHT)

            if stop_loss or take_profit:
                gross_value = coin_amount * current_price
                fee = gross_value * FEE_RATE
                net_value = gross_value - fee
                profit = net_value - TRADE_AMOUNT_USDT

                balance += net_value
                trades.append(profit)
                in_position = False

    # Hitung nilai akhir jika masih ada posisi terbuka
    final_equity = balance + (coin_amount * df.iloc[-1]["close"] if in_position else 0)
    total_trades = len(trades)
    wins = len([p for p in trades if p > 0])
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0

    print("\n=== HASIL BACKTESTING ===")
    print(f"Periode Uji      : {DAYS_TO_TEST} hari ({len(df)} candle)")
    print(f"Modal Awal       : ${INITIAL_BALANCE:.2f}")
    print(f"Saldo Akhir      : ${final_equity:.2f} ({((final_equity - INITIAL_BALANCE) / INITIAL_BALANCE * 100):.2f}%)")
    print(f"Total Transaksi  : {total_trades} kali")
    print(f"Win Rate         : {win_rate:.2f}%")


if __name__ == "__main__":
    run_backtest()