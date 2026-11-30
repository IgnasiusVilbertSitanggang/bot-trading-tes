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

# Konfigurasi Logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# --- KONFIGURASI STRATEGI & FILE ---
SYMBOL = "BTC/USDT"
TIMEFRAME = "15m"
RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70
SR_LOOKBACK = 50
SR_TOLERANCE = 0.005
TRADE_AMOUNT_USDT = 50.0
STATE_FILE = "state.json"

RSS_FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://news.google.com/rss/search?q=bitcoin+crypto&hl=en-US&gl=US&ceid=US:en",
]

# State sentimen berita di memori
market_state = {
    "sentiment": "NEUTRAL",
    "confidence": 0.0,
    "reason": "Menunggu pembaruan berita pertama.",
}

gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# ==========================================
# 1. MANAJEMEN STATE (PERSISTENCE)
# ==========================================
def load_state() -> dict:
  """Memuat status posisi dari state.json jika tersedia."""
  default_state = {
      "in_position": False,
      "entry_price": 0.0,
      "coin_amount": 0.0,
  }
  if not os.path.exists(STATE_FILE):
    return default_state
  try:
    with open(STATE_FILE, "r", encoding="utf-8") as f:
      data = json.load(f)
      logging.info(f"[State] Status berhasil dimuat dari {STATE_FILE}: {data}")
      return {**default_state, **data}
  except Exception as e:
    logging.error(
        f"[State] Gagal membaca {STATE_FILE}, menggunakan default: {e}"
    )
    return default_state


def save_state(state: dict):
  """Menyimpan status posisi ke file sementara lalu menimpa state.json secara atomik."""
  temp_file = f"{STATE_FILE}.tmp"
  try:
    with open(temp_file, "w", encoding="utf-8") as f:
      json.dump(state, f, indent=2)
    os.replace(temp_file, STATE_FILE)
    logging.info(f"[State] Status tersimpan ke {STATE_FILE}: {state}")
  except Exception as e:
    logging.error(f"[State] Gagal menyimpan status: {e}")


# ==========================================
# 2. MODUL SENTIMEN BERITA (RSS + GEMINI)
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
    Evaluasi dampak kumpulan judul berita terbaru berikut terhadap harga {symbol} dalam 1-4 jam ke depan.

    Judul Berita Terbaru:
    {formatted_news}

    Aturan:
    - BULLISH: Adopsi institusi besar, persetujuan regulasi positif, arus masuk ETF tinggi.
    - BEARISH: Peretasan besar (hack), gugatan/larangan regulasi ketat, kebangkrutan entitas besar, kepanikan pasar.
    - NEUTRAL: Berita rutin, opini analis biasa, atau sentimen campuran.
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

      market_state["sentiment"] = analysis["sentiment"]
      market_state["confidence"] = analysis["confidence"]
      market_state["reason"] = analysis["reason"]

      logging.info(
          f"[News LLM] Sentimen: {analysis['sentiment']} "
          f"(Conf: {analysis['confidence']:.2f}) | {analysis['reason']}"
      )
    except Exception as e:
      logging.error(f"[News LLM] Gagal memproses berita: {e}")

    await asyncio.sleep(300)


# ==========================================
# 3. MODUL ANALISIS TEKNIKAL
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
# 4. ENGINE KEPUTUSAN & EKSEKUSI ORDER
# ==========================================
class MultiFactorBot:

  def __init__(self, exchange):
    self.exchange = exchange
    self.state = load_state()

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

    near_support = abs(current_price - support) / support <= SR_TOLERANCE
    near_resistance = (
        abs(current_price - resistance) / resistance <= SR_TOLERANCE
    )

    posisi_str = (
        f"HOLDING {self.state['coin_amount']:.6f} @ {self.state['entry_price']:.2f}"
        if self.state["in_position"]
        else "KOSONG"
    )
    logging.info(
        f"Harga: {current_price:.2f} | RSI: {current_rsi:.2f} | "
        f"Supp: {support:.2f} | Res: {resistance:.2f} | "
        f"Sentimen: {sentiment} | Posisi: {posisi_str}"
    )

    if not self.state["in_position"]:
      if sentiment == "BEARISH" and confidence >= 0.75:
        logging.info("Sinyal BUY diblokir oleh filter sentimen BEARISH.")
        return "HOLD"

      if near_support and current_rsi <= RSI_OVERSOLD:
        return "BUY"

    elif self.state["in_position"]:
      stop_loss_hit = current_price <= self.state["entry_price"] * 0.98
      take_profit_signal = near_resistance or (current_rsi >= RSI_OVERBOUGHT)

      if stop_loss_hit:
        logging.warning("Stop Loss (-2%) terpicu!")
        return "SELL"
      if take_profit_signal:
        return "SELL"

    return "HOLD"

  async def execute_trade(self, signal: str, current_price: float):
    if signal == "BUY":
      raw_amount = TRADE_AMOUNT_USDT / current_price
      # Sesuaikan presisi desimal agar valid sesuai aturan lot size Binance
      amount = float(self.exchange.amount_to_precision(SYMBOL, raw_amount))
      logging.info(
          f">>> EKSEKUSI BUY {amount} {SYMBOL} di harga ~{current_price}"
      )

      # Hapus tanda '#' pada baris di bawah untuk mengirim order nyata ke Testnet:
      # order = await self.exchange.create_market_buy_order(SYMBOL, amount)
      # filled_amount = float(order.get("filled", amount))
      # avg_price = float(order.get("average") or current_price)

      # Gunakan nilai simulasi ini selama baris order di atas masih dikomentari:
      filled_amount = amount
      avg_price = current_price

      self.state["in_position"] = True
      self.state["entry_price"] = avg_price
      self.state["coin_amount"] = filled_amount
      save_state(self.state)

    elif signal == "SELL":
      amount_to_sell = float(
          self.exchange.amount_to_precision(SYMBOL, self.state["coin_amount"])
      )
      logging.info(
          f"<<< EKSEKUSI SELL {amount_to_sell} {SYMBOL} di harga ~{current_price}"
      )

      # Hapus tanda '#' pada baris di bawah untuk mengirim order nyata ke Testnet:
      # order = await self.exchange.create_market_sell_order(SYMBOL, amount_to_sell)

      self.state["in_position"] = False
      self.state["entry_price"] = 0.0
      self.state["coin_amount"] = 0.0
      save_state(self.state)

  async def run_trading_loop(self):
    # Memuat aturan presisi pasar (lot size & tick size) sebelum loop berjalan
    await self.exchange.load_markets()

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
        logging.error(f"Gangguan jaringan exchange: {e}")
      except Exception as e:
        logging.error(f"Error pada loop trading: {e}")

      await asyncio.sleep(15)


# ==========================================
# 5. ENTRY POINT UTAMA
# ==========================================
async def main():
  exchange = ccxt.binance({
      "apiKey": os.getenv("BINANCE_API_KEY", ""),
      "secret": os.getenv("BINANCE_SECRET_KEY", ""),
      "enableRateLimit": True,
  })
  exchange.set_sandbox_mode(True)

  bot = MultiFactorBot(exchange)

  try:
    await asyncio.gather(
        fetch_news_sentiment_worker(),
        bot.run_trading_loop(),
    )
  finally:
    await exchange.close()


if __name__ == "__main__":
  asyncio.run(main())