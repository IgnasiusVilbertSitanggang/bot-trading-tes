import asyncio
import json
import logging
import os
import ccxt.async_support as ccxt
import feedparser
from google import genai
from google.genai import types
import pandas as pd
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("futures_bot.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)

# --- KONFIGURASI FUTURES ---
SYMBOL = "BTC/USDT:USDT"  # Format simbol USD-M Perpetual di CCXT
TIMEFRAME = "15m"
LEVERAGE = 5  # Leverage 5x (jaga tetap rendah saat pengujian)
MARGIN_USDT = 50.0  # Modal margin per posisi (nilai posisi = 50 * 5 = 250 USDT)
STATE_FILE = "futures_state.json"

RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70
SR_LOOKBACK = 50
SR_TOLERANCE = 0.005

RSS_FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://news.google.com/rss/search?q=bitcoin+crypto&hl=en-US&gl=US&ceid=US:en",
]

market_state = {
    "sentiment": "NEUTRAL",
    "confidence": 0.0,
    "reason": "Menunggu pembaruan berita pertama.",
}

gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# ==========================================
# 1. MANAJEMEN STATE (LONG / SHORT / NONE)
# ==========================================
def load_state() -> dict:
  default_state = {
      "position": "NONE",  # "NONE", "LONG", atau "SHORT"
      "entry_price": 0.0,
      "contracts": 0.0,
  }
  if not os.path.exists(STATE_FILE):
    return default_state
  try:
    with open(STATE_FILE, "r", encoding="utf-8") as f:
      return {**default_state, **json.load(f)}
  except Exception:
    return default_state


def save_state(state: dict):
  temp_file = f"{STATE_FILE}.tmp"
  with open(temp_file, "w", encoding="utf-8") as f:
    json.dump(state, f, indent=2)
  os.replace(temp_file, STATE_FILE)


# ==========================================
# 2. MODUL SENTIMEN BERITA
# ==========================================
class MarketSentimentSchema(BaseModel):
  sentiment: str = Field(
      description="Hanya boleh 'BULLISH', 'NEUTRAL', atau 'BEARISH'"
  )
  confidence: float = Field(description="Tingkat keyakinan dari 0.0 sampai 1.0")
  reason: str = Field(description="Alasan singkat maksimal 1 kalimat")


async def get_latest_crypto_news(limit: int = 8) -> list:
  def _fetch_rss():
    headlines = []
    for url in RSS_FEEDS:
      feed = feedparser.parse(url)
      for entry in feed.entries[:5]:
        title = entry.get("title", "")
        if title and title not in headlines:
          headlines.append(title)
    return headlines[:limit]

  return await asyncio.to_thread(_fetch_rss)


async def analyze_with_gemini(headlines: list, symbol: str = "BTC") -> dict:
  if not headlines:
    return {
        "sentiment": "NEUTRAL",
        "confidence": 0.0,
        "reason": "Tidak ada berita baru.",
    }

  formatted_news = "\n".join([f"- {title}" for title in headlines])
  prompt = f"""
    Evaluasi dampak berita terbaru berikut terhadap harga {symbol} dalam 1-4 jam ke depan:
    {formatted_news}
    Klasifikasikan sebagai BULLISH, BEARISH, atau NEUTRAL.
    """
  response = await gemini_client.aio.models.generate_content(
      model="gemini-3.8-flash",
      contents=prompt,
      config=types.GenerateContentConfig(
          response_mime_type="application/json",
          response_schema=MarketSentimentSchema,
          temperature=0.1,
      ),
  )
  return json.loads(response.text)


async def fetch_news_sentiment_worker():
  while True:
    try:
      headlines = await get_latest_crypto_news(limit=8)
      analysis = await analyze_with_gemini(headlines, symbol="BTC")
      market_state.update(analysis)
      logging.info(
          f"[News LLM] {analysis['sentiment']} ({analysis['confidence']:.2f}) |"
          f" {analysis['reason']}"
      )
    except Exception as e:
      logging.error(f"[News LLM] Error: {e}")
    await asyncio.sleep(300)


# ==========================================
# 3. ANALISIS TEKNIKAL
# ==========================================
def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
  delta = df["close"].diff()
  gain = (delta.where(delta > 0, 0)).ewm(alpha=1 / period, adjust=False).mean()
  loss = (-delta.where(delta < 0, 0)).ewm(alpha=1 / period, adjust=False).mean()
  rs = gain / loss
  return 100 - (100 / (1 + rs))


def detect_support_resistance(df: pd.DataFrame, lookback: int = 50) -> tuple:
  recent_data = df.iloc[-(lookback + 1) : -1]
  return recent_data["low"].min(), recent_data["high"].max()


# ==========================================
# 4. ENGINE FUTURES (LONG & SHORT)
# ==========================================
class FuturesBot:

  def __init__(self, exchange):
    self.exchange = exchange
    self.state = load_state()

  async def setup_futures(self):
    await self.exchange.load_markets()
    try:
      await self.exchange.set_leverage(LEVERAGE, SYMBOL)
      logging.info(f"[Setup] Leverage {SYMBOL} diatur ke {LEVERAGE}x")
    except Exception as e:
      logging.warning(
          f"[Setup] Info leverage (bisa diabaikan jika sudah sesuai): {e}"
      )

  async def fetch_market_data(self) -> pd.DataFrame:
    ohlcv = await self.exchange.fetch_ohlcv(
        SYMBOL, timeframe=TIMEFRAME, limit=100
    )
    df = pd.DataFrame(
        ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df["rsi"] = calculate_rsi(df, RSI_PERIOD)
    return df

  def evaluate_signals(
      self,
      current_price: float,
      current_rsi: float,
      support: float,
      resistance: float,
  ) -> str:
    sentiment = market_state["sentiment"]
    confidence = market_state["confidence"]
    pos = self.state["position"]

    near_support = abs(current_price - support) / support <= SR_TOLERANCE
    near_resistance = (
        abs(current_price - resistance) / resistance <= SR_TOLERANCE
    )

    logging.info(
        f"Harga: {current_price:.2f} | RSI: {current_rsi:.2f} | "
        f"Supp: {support:.2f} | Res: {resistance:.2f} | "
        f"Sentimen: {sentiment} | Posisi: {pos}"
    )

    # --- SAAT TIDAK ADA POSISI ---
    if pos == "NONE":
      # Peluang LONG: dekat Support + RSI Oversold + tidak ada FUD ekstrem
      if near_support and current_rsi <= RSI_OVERSOLD:
        if sentiment == "BEARISH" and confidence >= 0.75:
          logging.info("Sinyal OPEN_LONG diblokir oleh berita BEARISH.")
          return "HOLD"
        return "OPEN_LONG"

      # Peluang SHORT: dekat Resistance + RSI Overbought + tidak ada FOMO ekstrem
      if near_resistance and current_rsi >= RSI_OVERBOUGHT:
        if sentiment == "BULLISH" and confidence >= 0.75:
          logging.info("Sinyal OPEN_SHORT diblokir oleh berita BULLISH.")
          return "HOLD"
        return "OPEN_SHORT"

    # --- SAAT MEMEGANG POSISI LONG ---
    elif pos == "LONG":
      # Stop Loss -1.5% pergerakan harga (setara -7.5% margin pada leverage 5x)
      stop_loss = current_price <= self.state["entry_price"] * 0.985
      take_profit = near_resistance or (current_rsi >= 65)
      if stop_loss or take_profit:
        return "CLOSE_LONG"

    # --- SAAT MEMEGANG POSISI SHORT ---
    elif pos == "SHORT":
      # Stop Loss +1.5% kenaikan harga (setara -7.5% margin pada leverage 5x)
      stop_loss = current_price >= self.state["entry_price"] * 1.015
      take_profit = near_support or (current_rsi <= 35)
      if stop_loss or take_profit:
        return "CLOSE_SHORT"

    return "HOLD"

  async def execute_trade(self, signal: str, current_price: float):
    notional_value = MARGIN_USDT * LEVERAGE
    raw_contracts = notional_value / current_price
    amount = float(self.exchange.amount_to_precision(SYMBOL, raw_contracts))

    if signal == "OPEN_LONG":
      logging.info(
          f">>> OPEN LONG {amount} {SYMBOL} (~{notional_value} USDT) @"
          f" {current_price}"
      )
      order = await self.exchange.create_market_buy_order(SYMBOL, amount)
      self.state = {
          "position": "LONG",
          "entry_price": float(order.get("average") or current_price),
          "contracts": float(order.get("filled", amount)),
      }
      save_state(self.state)

    elif signal == "OPEN_SHORT":
      logging.info(
          f">>> OPEN SHORT {amount} {SYMBOL} (~{notional_value} USDT) @"
          f" {current_price}"
      )
      order = await self.exchange.create_market_sell_order(SYMBOL, amount)
      self.state = {
          "position": "SHORT",
          "entry_price": float(order.get("average") or current_price),
          "contracts": float(order.get("filled", amount)),
      }
      save_state(self.state)

    elif signal == "CLOSE_LONG":
      qty = float(
          self.exchange.amount_to_precision(SYMBOL, self.state["contracts"])
      )
      logging.info(f"<<< CLOSE LONG {qty} {SYMBOL} @ {current_price}")
      await self.exchange.create_market_sell_order(
          SYMBOL, qty, params={"reduceOnly": True}
      )
      self.state = {"position": "NONE", "entry_price": 0.0, "contracts": 0.0}
      save_state(self.state)

    elif signal == "CLOSE_SHORT":
      qty = float(
          self.exchange.amount_to_precision(SYMBOL, self.state["contracts"])
      )
      logging.info(f"<<< CLOSE SHORT {qty} {SYMBOL} @ {current_price}")
      await self.exchange.create_market_buy_order(
          SYMBOL, qty, params={"reduceOnly": True}
      )
      self.state = {"position": "NONE", "entry_price": 0.0, "contracts": 0.0}
      save_state(self.state)

  async def run_trading_loop(self):
    await self.setup_futures()
    while True:
      try:
        df = await self.fetch_market_data()
        current_price = df["close"].iloc[-1]
        current_rsi = df["rsi"].iloc[-1]
        support, resistance = detect_support_resistance(df, SR_LOOKBACK)

        signal = self.evaluate_signals(
            current_price, current_rsi, support, resistance
        )
        if signal != "HOLD":
          await self.execute_trade(signal, current_price)

      except ccxt.NetworkError as e:
        logging.error(f"Gangguan jaringan: {e}")
      except Exception as e:
        logging.error(f"Error pada loop Futures: {e}")

      await asyncio.sleep(15)


# ==========================================
# 5. ENTRY POINT UTAMA
# ==========================================
async def main():
  # Pastikan ccxt versi terbaru terpasang (pip install -U ccxt)
  exchange = ccxt.binance({
      "timeout": 30000,
      "apiKey": os.getenv("BINANCE_DEMO_API_KEY", ""),
      "secret": os.getenv("BINANCE_DEMO_SECRET_KEY", ""),
      "enableRateLimit": True,
      "options": {
          "defaultType": "future",
          "fetchMarkets": ["linear"],  # Hanya muat pasar USD-M Futures
      },
  })
  # Mengarahkan koneksi ke Binance Demo Trading (demo-fapi.binance.com)
  exchange.enable_demo_trading(True)

  bot = FuturesBot(exchange)
  try:
    await asyncio.gather(
        fetch_news_sentiment_worker(),
        bot.run_trading_loop(),
    )
  finally:
    await exchange.close()


if __name__ == "__main__":
  asyncio.run(main())