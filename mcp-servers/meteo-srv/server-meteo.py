"""
Server MCP "meteo" — studio.

Espone un tool `get_weather` che usa Open-Meteo (gratuito, senza API key):
  1. geocoding: nome città -> coordinate
  2. forecast:  coordinate  -> meteo attuale

Trasporto: stdio. L'host avvia questo script come sottoprocesso e
dialoga via stdin/stdout in JSON-RPC.

IMPORTANTE: con stdio, stdout è riservato al protocollo.
Mai usare print(): i log vanno su stderr (vedi logging qui sotto).
"""

__version__ = "0.1.0"  # SemVer; l'host la legge all'avvio (serverInfo.version)

import logging
import sys

import httpx
from mcp.server import MCPServer

logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s [meteo-mcp] %(levelname)s %(message)s",
)
log = logging.getLogger("meteo")

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Codici meteo WMO usati da Open-Meteo -> descrizione breve
WMO_CODES = {
    0: "sereno", 1: "prevalentemente sereno", 2: "parzialmente nuvoloso", 3: "coperto",
    45: "nebbia", 48: "nebbia con brina",
    51: "pioviggine leggera", 53: "pioviggine", 55: "pioviggine intensa",
    61: "pioggia leggera", 63: "pioggia", 65: "pioggia forte",
    71: "neve leggera", 73: "neve", 75: "neve forte",
    80: "rovesci leggeri", 81: "rovesci", 82: "rovesci violenti",
    95: "temporale", 96: "temporale con grandine", 99: "temporale forte con grandine",
}

mcp = MCPServer("meteo", version=__version__)


@mcp.tool()
async def get_weather(city: str) -> dict:
    """Restituisce il meteo ATTUALE di una città: temperatura (°C), condizioni,
    umidità (%) e vento (km/h).

    Usalo quando l'utente chiede che tempo fa adesso in un luogo specifico.
    NON fornisce previsioni per i giorni futuri.

    Args:
        city: Nome della città, in italiano o inglese (es. "Milano", "Rome", "Napoli").
              Se il nome è ambiguo, aggiungi il paese: "Paris, France".
    """
    log.info("get_weather(city=%r)", city)
    try:
        return await _fetch_weather(city)
    except httpx.HTTPError as e:
        # Un'eccezione non gestita arriverebbe al modello come un generico
        # "Error executing tool": meglio un messaggio che spieghi cosa è successo.
        log.exception("Errore chiamando Open-Meteo")
        return {"errore": f"Servizio meteo non raggiungibile ({type(e).__name__}). Riprova più tardi."}


async def _fetch_weather(city: str) -> dict:
    name = city.split(",")[0].strip()

    async with httpx.AsyncClient(timeout=10) as http:
        # 1. Geocoding
        geo = await http.get(
            GEOCODING_URL,
            params={"name": name, "count": 1, "language": "it", "format": "json"},
        )
        geo.raise_for_status()
        results = geo.json().get("results") or []
        if not results:
            # Errore "utile": spiega al modello come correggersi
            return {
                "errore": f"Città '{city}' non trovata. "
                          "Riprova con il nome in inglese o aggiungendo il paese."
            }
        place = results[0]

        # 2. Meteo attuale
        fc = await http.get(
            FORECAST_URL,
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
                "timezone": "auto",
            },
        )
        fc.raise_for_status()
        current = fc.json()["current"]

    # Output compatto: solo i campi utili al modello, non l'intero JSON dell'API
    return {
        "citta": place.get("name"),
        "paese": place.get("country"),
        "ora_locale": current.get("time"),
        "temperatura_c": current.get("temperature_2m"),
        "condizioni": WMO_CODES.get(current.get("weather_code"), "sconosciute"),
        "umidita_percento": current.get("relative_humidity_2m"),
        "vento_kmh": current.get("wind_speed_10m"),
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")