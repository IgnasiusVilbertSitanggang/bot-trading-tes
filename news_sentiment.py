import asyncio
import json
import logging
import os
import aiohttp
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# Inisialisasi client Gemini (otomatis membaca env variable GEMINI_API_KEY)
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
CRYPTOPANIC_TOKEN = os.getenv("CRYPTOPANIC_API_KEY")


# Skema output terstruktur agar balasan LLM konsisten & mudah dibaca bot
class MarketSentimentSchema(BaseModel):
  sentiment: str = Field(
      description=(
          "Klasifikasi sentimen keseluruhan: hanya boleh 'BULLISH', 'NEUTRAL',"
          " atau 'BEARISH'"
      )
  )
  confidence: float = Field(
      description="Tingkat keyakinan analisis dari 0.0 sampai 1.0"
  )
  reason: str = Field(
      description="Alasan singkat maksimal 1 kalimat mengapa sentimen tersebut dipilih"
  )


async def get_latest_crypto_news(
    currency: str = "Bitcoin", limit: int = 8
) -> list:
  """Mengambil judul berita kripto terbaru dari RSS Feed secara gratis tanpa API Key."""

  def _fetch_rss():
    headlines = []
    for url in RSS_FEEDS:
      feed = feedparser.parse(url)
      for entry in feed.entries[:5]:
        title = entry.get("title", "")
        if title and title not in headlines:
          headlines.append(title)
    return headlines[:limit]

  # Menjalankan parser RSS di thread terpisah agar tidak memblokir event loop asyncio
  return await asyncio.to_thread(_fetch_rss)


async def analyze_with_gemini(headlines: list, symbol: str = "BTC") -> dict:
  """Mengirim kumpulan judul berita ke Gemini Flash untuk dinilai sentimennya."""
  if not headlines:
    return {
        "sentiment": "NEUTRAL",
        "confidence": 0.0,
        "reason": "Tidak ada berita baru.",
    }

  formatted_news = "\n".join([f"- {title}" for title in headlines])
  prompt = f"""
    Kamu adalah analis kuantitatif pasar kripto. Evaluasi dampak kumpulan judul berita terbaru berikut terhadap harga {symbol} dalam jangka pendek (1-4 jam ke depan).
    
    Judul Berita Terbaru:
    {formatted_news}
    
    Aturan Klasifikasi:
    - BULLISH: Adopsi institusi besar, persetujuan regulasi positif, arus masuk ETF tinggi, atau katalis kenaikan harga kuat.
    - BEARISH: Peretasan besar (hack), gugatan hukum/larangan regulasi ketat, kebangkrutan entitas besar, atau kepanikan pasar (FUD).
    - NEUTRAL: Berita rutin, opini analis biasa, atau sentimen campuran yang saling meniadakan.
    """

  # Menggunakan client.aio agar pemanggilan API bersifat non-blocking (async)
  response = await gemini_client.aio.models.generate_content(
      model="gemini-2.5-flash",
      contents=prompt,
      config=types.GenerateContentConfig(
          response_mime_type="application/json",
          response_schema=MarketSentimentSchema,
          temperature=0.1,  # Rendah agar hasil klasifikasi konsisten & objektif
      ),
  )

  return json.loads(response.text)


# --- INTEGRASI KE BACKGROUND WORKER BOT ---
async def fetch_news_sentiment_worker(market_state: dict):
  while True:
    try:
      headlines = await get_latest_crypto_news(currency="BTC", limit=8)
      analysis = await analyze_with_gemini(headlines, symbol="BTC")

      market_state["sentiment"] = analysis["sentiment"]
      market_state["confidence"] = analysis["confidence"]
      market_state["reason"] = analysis["reason"]

      logging.info(
          f"[News LLM] Sentimen: {analysis['sentiment']} "
          f"(Conf: {analysis['confidence']:.2f}) | Alasan: {analysis['reason']}"
      )

    except Exception as e:
      logging.error(f"[News LLM] Gagal memproses sentimen berita: {e}")

    # Jalankan setiap 5 menit (300 detik) untuk menghemat kuota API
    await asyncio.sleep(300)