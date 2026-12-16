"""
Phase 7 live data helpers for dynamic farmer queries.

Mandi prices:
  - Uses the Data.gov.in Agmarknet commodity-price resource when an API key is
    configured through DATA_GOV_IN_API_KEY or AGMARKNET_API_KEY.
  - Falls back to official eNAM/Agmarknet portal guidance without inventing
    prices when a key or usable record is unavailable.

Weather:
  - Uses Open-Meteo forecast data for low-friction local demo forecasts.
  - Keeps IMD/Mausam as the official farmer-facing verification source.
"""

from __future__ import annotations

import os
import logging
import re
from datetime import datetime, timezone
from typing import Any, Optional

import requests

from language_policy import detect_answer_language, is_hinglish_language, normalise_answer_language


AGMARKNET_RESOURCE_ID = os.environ.get(
    "AGMARKNET_RESOURCE_ID",
    "9ef84268-d588-465a-a308-a864a43d0070",
)
AGMARKNET_API_BASE = os.environ.get(
    "AGMARKNET_API_BASE",
    "https://api.data.gov.in/resource",
)
ENAM_LIVE_PRICE_URL = "https://enam.gov.in/dashboard/live_price"
AGMARKNET_PORTAL_URL = "https://agmarknet.gov.in/"
IMD_URL = "https://mausam.imd.gov.in/"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"

COMMODITY_ALIASES = {
    "soybean": "Soyabean",
    "soyabean": "Soyabean",
    "soya": "Soyabean",
    "wheat": "Wheat",
    "gehu": "Wheat",
    "gehun": "Wheat",
    "rice": "Rice",
    "dhan": "Paddy",
    "paddy": "Paddy",
    "cotton": "Cotton",
    "kapas": "Cotton",
    "onion": "Onion",
    "pyaz": "Onion",
    "potato": "Potato",
    "aloo": "Potato",
    "tomato": "Tomato",
    "maize": "Maize",
    "makka": "Maize",
    "mustard": "Mustard",
    "sarson": "Mustard",
    "gram": "Gram",
    "chana": "Gram",
}

STATE_ALIASES = {
    "andhra pradesh": "Andhra Pradesh",
    "bihar": "Bihar",
    "gujarat": "Gujarat",
    "haryana": "Haryana",
    "karnataka": "Karnataka",
    "madhya pradesh": "Madhya Pradesh",
    "maharashtra": "Maharashtra",
    "odisha": "Odisha",
    "punjab": "Punjab",
    "rajasthan": "Rajasthan",
    "telangana": "Telangana",
    "uttar pradesh": "Uttar Pradesh",
    "west bengal": "West Bengal",
}

LOCATION_COORDS = {
    "ahmedabad": (23.0225, 72.5714, "Ahmedabad"),
    "bhopal": (23.2599, 77.4126, "Bhopal"),
    "delhi": (28.6139, 77.2090, "Delhi"),
    "hyderabad": (17.3850, 78.4867, "Hyderabad"),
    "indore": (22.7196, 75.8577, "Indore"),
    "jaipur": (26.9124, 75.7873, "Jaipur"),
    "kolkata": (22.5726, 88.3639, "Kolkata"),
    "lucknow": (26.8467, 80.9462, "Lucknow"),
    "ludhiana": (30.9010, 75.8573, "Ludhiana"),
    "mumbai": (19.0760, 72.8777, "Mumbai"),
    "nagpur": (21.1458, 79.0882, "Nagpur"),
    "nashik": (19.9975, 73.7898, "Nashik"),
    "patna": (25.5941, 85.1376, "Patna"),
    "pune": (18.5204, 73.8567, "Pune"),
}

STATE_CAPITAL_COORDS = {
    "bihar": LOCATION_COORDS["patna"],
    "gujarat": LOCATION_COORDS["ahmedabad"],
    "madhya pradesh": LOCATION_COORDS["bhopal"],
    "maharashtra": LOCATION_COORDS["mumbai"],
    "punjab": LOCATION_COORDS["ludhiana"],
    "rajasthan": LOCATION_COORDS["jaipur"],
    "telangana": LOCATION_COORDS["hyderabad"],
    "uttar pradesh": LOCATION_COORDS["lucknow"],
    "west bengal": LOCATION_COORDS["kolkata"],
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_live_error(exc: Exception) -> str:
    """Return a short error string that is safe to show in API responses."""
    message = str(exc).strip() or "live data request failed"
    message = re.sub(
        r"([?&]?(?:api-key|api_key|key|token|access_token)=)[^&\s]+",
        r"\1[redacted]",
        message,
        flags=re.IGNORECASE,
    )
    for secret_name in [
        "DATA_GOV_IN_API_KEY",
        "AGMARKNET_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "LIVE_INGEST_TOKEN",
    ]:
        secret_value = os.environ.get(secret_name, "").strip()
        if secret_value:
            message = message.replace(secret_value, "[redacted]")
    if len(message) > 120:
        message = message[:117].rstrip() + "..."
    return message


def _request_json(url: str, params: dict[str, Any], timeout: int = 12) -> dict[str, Any]:
    try:
        response = requests.get(url, params=params, timeout=(3, timeout))
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        root = exc
        for _ in range(8):
            nested = root.__cause__ or root.__context__
            if nested is None or nested is root:
                break
            root = nested
        response = getattr(exc, "response", None)
        logging.getLogger("krishinyay.live_data").warning(
            "Live API request failed: provider=%s, error=%s, cause=%s, http_status=%s, tls_code=%s",
            "agmarknet" if url.startswith(AGMARKNET_API_BASE) else "weather",
            type(exc).__name__, type(root).__name__,
            response.status_code if response is not None else None,
            getattr(root, "verify_code", None),
        )
        raise


def _find_alias(text: str, aliases: dict[str, str]) -> Optional[str]:
    lowered = text.lower()
    for marker, value in aliases.items():
        if re.search(rf"\b{re.escape(marker)}\b", lowered):
            return value
    return None


def _answer_language(question: str) -> str:
    return detect_answer_language(question)


def _is_farmer_hindi(question: str, answer_language: Optional[str] = None) -> bool:
    resolved_language = normalise_answer_language(answer_language) or detect_answer_language(question)
    return is_hinglish_language(resolved_language)


def parse_commodity(question: str, explicit: Optional[str] = None) -> Optional[str]:
    if explicit:
        return explicit.strip()
    return _find_alias(question, COMMODITY_ALIASES)


def parse_state(question: str, explicit: Optional[str] = None) -> Optional[str]:
    if explicit:
        return explicit.strip()
    return _find_alias(question, STATE_ALIASES)


def _normalise_record(record: dict[str, Any]) -> dict[str, Any]:
    return {str(key).lower(): value for key, value in record.items()}


def _format_price(value: Any) -> str:
    try:
        return f"₹{float(value):,.0f}"
    except (TypeError, ValueError):
        return str(value or "not reported")


def _parse_record_date(value: Any) -> Optional[datetime]:
    """Parse the date shapes returned by Agmarknet without guessing locale."""
    text = str(value or "").strip()
    if not text:
        return None
    for pattern in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, pattern).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _validated_price_record(record: dict[str, Any]) -> bool:
    """Reject malformed numeric price triples before presenting them as facts."""
    try:
        minimum = float(record.get("min_price"))
        maximum = float(record.get("max_price"))
        modal = float(record.get("modal_price"))
    except (TypeError, ValueError):
        return False
    return minimum >= 0 and minimum <= modal <= maximum


def _base_dynamic_response(
    *,
    reason: str,
    answer: str,
    sources: list[dict[str, Any]],
    live_status: str,
    provider: str,
    live_data: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    fetched_at = _now_iso()
    tool_name = "mandi" if "mandi" in reason else "weather" if "weather" in reason else reason
    tool_status = (
        "success"
        if live_status == "success"
        else "needs_input"
        if live_status == "needs_more_input"
        else "unavailable"
    )
    units: dict[str, str] = {}
    if tool_name == "mandi":
        units = {"min_price": "INR/quintal", "max_price": "INR/quintal", "modal_price": "INR/quintal"}
    elif tool_name == "weather":
        units = {
            "current_temperature_c": "celsius",
            "current_precipitation_mm": "millimetres",
            "current_wind_kmh": "km/h",
            "rain_probability_max_percent": "percent",
            "rain_sum_mm": "millimetres",
        }
    return {
        "mode": "dynamic_router",
        "route": "dynamic_router",
        "route_reason": reason,
        "answer": answer,
        "sources": sources,
        "live_status": live_status,
        "data_provider": provider,
        "fetched_at": fetched_at,
        "live_data": live_data or {},
        "tool_result": {
            "tool_name": tool_name,
            "status": tool_status,
            "provider": provider,
            "observed_at": fetched_at,
            "fields": live_data or {},
            "units": units,
            "source_urls": [source.get("url", "") for source in sources if source.get("url")],
            "freshness_status": "fresh" if live_status == "success" else "unknown",
            "error_code": None if live_status == "success" else live_status,
        },
    }


def _mandi_sources(text: str = "Current mandi prices should be checked on official live market data sources.") -> list[dict[str, Any]]:
    return [
        {
            "display": "Data.gov.in Agmarknet Commodity Prices",
            "url": f"{AGMARKNET_API_BASE}/{AGMARKNET_RESOURCE_ID}",
            "similarity": None,
            "category": "market_prices",
            "state": "india",
            "source": "live_portal",
            "doc_type": "Live API",
            "text": text,
        },
        {
            "display": "eNAM Live Price Dashboard",
            "url": ENAM_LIVE_PRICE_URL,
            "similarity": None,
            "category": "market_prices",
            "state": "india",
            "source": "official_portal",
            "doc_type": "Live Portal",
            "text": "Use the official live portal to verify prices before selling.",
        },
    ]


def _public_mandi_fallback(question: str, commodity: str, state: Optional[str],
                           district: Optional[str], market: Optional[str], farmer_hindi: bool) -> Optional[dict[str, Any]]:
    from mandi_public import lookup
    try:
        report = lookup(commodity, question, state=state, district=district, market=market)
    except (requests.RequestException, ValueError, KeyError, TypeError):
        logging.getLogger("krishinyay.live_data").warning("Official AGMARKNET fallback unavailable")
        return None
    status = report.pop("status")
    sources = [{
        "display": "AGMARKNET Official Market Price Report", "url": "https://agmarknet.gov.in/",
        "category": "market_prices", "state": report.get("state", state or "india"),
        "source": "official_portal", "doc_type": "Live API", "similarity": None,
        "text": "Official market-specific report; the observation date and unit are preserved.",
    }]
    if status == "needs_more_input":
        suggestions = report.get("suggestions", [])
        answer = (f"{commodity} ka bhav kis mandi mein chahiye? Mandi/city aur state batayein (jaise Indore APMC, Madhya Pradesh)."
                  if farmer_hindi else f"Which mandi do you mean for {commodity}? Tell me the market/city and state (for example, Indore APMC, Madhya Pradesh).")
        if suggestions:
            answer += ("\nOfficial report mein available mandis: " if farmer_hindi else "\nMarkets listed for this commodity: ") + "; ".join(suggestions)
        result = _base_dynamic_response(reason="mandi_price_live_data", answer=answer, sources=sources,
                                        live_status=status, provider="agmarknet.gov.in", live_data={"commodity": commodity, **report})
        result["missing_fields"] = ["market"]
        return result
    if status not in {"success", "stale"}:
        return None
    price = f"{report['reported_price']:,.2f}".rstrip("0").rstrip(".")
    unit = report["price_unit"]
    amount = f"₹{price}/quintal" if re.sub(r"[^a-z]", "", unit.lower()) == "rsquintal" else f"{price} {unit}"
    place = f"{report['market']}, {report['state']}"
    date = report["arrival_date"]
    if farmer_hindi:
        answer = f"Official AGMARKNET report: {place} mein {report['variety']} ka reported bhav {amount} tha ({date})."
        if not report["is_today"]:
            answer += " Yeh aaj ka live quote nahi hai; yeh latest available dated report hai."
        answer += " Bechne se pehle apni mandi mein bhav verify karein."
    else:
        answer = f"Official AGMARKNET report: {report['variety']} at {place} was reported at {amount} on {date}."
        if not report["is_today"]:
            answer += " This is the latest available dated report, not today's live quote."
        answer += " Verify the price with your mandi before selling."
    sources[0]["text"] = answer
    return _base_dynamic_response(reason="mandi_price_live_data", answer=answer, sources=sources,
                                  live_status=status, provider="agmarknet.gov.in", live_data={"commodity": commodity, **report})


def get_mandi_price_snapshot(
    question: str,
    *,
    commodity: Optional[str] = None,
    state: Optional[str] = None,
    district: Optional[str] = None,
    market: Optional[str] = None,
    answer_language: Optional[str] = None,
) -> dict[str, Any]:
    commodity_name = parse_commodity(question, commodity)
    state_name = parse_state(question, state)
    api_key = (os.environ.get("DATA_GOV_IN_API_KEY") or os.environ.get("AGMARKNET_API_KEY") or "").strip()
    farmer_hindi = _is_farmer_hindi(question, answer_language)

    if not commodity_name:
        answer = (
            "Mandi bhav live hota hai. Kaunsi commodity ka bhav chahiye? "
            "State/district/market bhi batayenge to current price lookup zyada useful hoga. "
            f"Official eNAM dashboard: {ENAM_LIVE_PRICE_URL}"
            if farmer_hindi
            else (
                "Mandi prices are live. Tell me the commodity name and, ideally, "
                "state/district/market so I can look up the current price. You can also "
                f"check the official eNAM dashboard: {ENAM_LIVE_PRICE_URL}"
            )
        )
        return _base_dynamic_response(
            reason="mandi_price_live_data",
            answer=answer,
            sources=_mandi_sources(),
            live_status="needs_more_input",
            provider="data.gov.in_agmarknet",
        )

    public_primary = os.environ.get("MANDI_PRIMARY_PROVIDER", "data_gov_in").strip() == "agmarknet_public"
    if public_primary:
        fallback = _public_mandi_fallback(question, commodity_name, state_name, district, market, farmer_hindi)
        if fallback:
            return fallback

    if not api_key:
        answer = (
            f"{commodity_name} commodity detect ho gayi hai, lekin live mandi API access "
            "is machine par not configured hai. DATA_GOV_IN_API_KEY ya AGMARKNET_API_KEY set karein, "
            f"ya current bhav eNAM par verify karein: {ENAM_LIVE_PRICE_URL}"
            if farmer_hindi
            else (
                f"I detected the commodity as {commodity_name}, but live mandi API access "
                "is not configured on this machine. Set DATA_GOV_IN_API_KEY or "
                f"AGMARKNET_API_KEY, or verify current prices on eNAM: {ENAM_LIVE_PRICE_URL}"
            )
        )
        return _base_dynamic_response(
            reason="mandi_price_live_data",
            answer=answer,
            sources=_mandi_sources("Agmarknet API key is required for live API price lookup."),
            live_status="unavailable_missing_api_key",
            provider="data.gov.in_agmarknet",
            live_data={"commodity": commodity_name, "state": state_name or ""},
        )

    params: dict[str, Any] = {
        "api-key": api_key,
        "format": "json",
        "limit": int(os.environ.get("AGMARKNET_LIMIT", "10")),
        "filters[commodity]": commodity_name,
    }
    if state_name:
        params["filters[state]"] = state_name
    if district:
        params["filters[district]"] = district
    if market:
        params["filters[market]"] = market

    try:
        payload = _request_json(f"{AGMARKNET_API_BASE}/{AGMARKNET_RESOURCE_ID}", params)
    except Exception as exc:
        if isinstance(exc, requests.RequestException) and not public_primary:
            fallback = _public_mandi_fallback(question, commodity_name, state_name, district, market, farmer_hindi)
            if fallback:
                return fallback
        safe_error = _sanitize_live_error(exc)
        answer = (
            f"Abhi {commodity_name} ka live mandi bhav fetch nahi ho paya "
            f"({safe_error}). Bechne se pehle eNAM par verify karein: {ENAM_LIVE_PRICE_URL}"
            if farmer_hindi
            else (
                f"I could not fetch live {commodity_name} mandi prices right now "
                f"({safe_error}). Please verify on eNAM before making a sale decision: "
                f"{ENAM_LIVE_PRICE_URL}"
            )
        )
        return _base_dynamic_response(
            reason="mandi_price_live_data",
            answer=answer,
            sources=_mandi_sources("Live Agmarknet request failed; fallback portal is provided."),
            live_status="unavailable_api_error",
            provider="data.gov.in_agmarknet",
            live_data={"commodity": commodity_name, "state": state_name or ""},
        )

    records = [_normalise_record(record) for record in payload.get("records", [])]
    exact_records = [
        record
        for record in records
        if str(record.get("commodity", "")).strip().casefold() == commodity_name.casefold()
        and (not state_name or str(record.get("state", "")).strip().casefold() == state_name.casefold())
    ]
    valid_records = [record for record in exact_records if _validated_price_record(record)]
    valid_records.sort(
        key=lambda record: _parse_record_date(record.get("arrival_date") or record.get("date"))
        or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    records = valid_records
    if not records:
        state_part = f" in {state_name}" if state_name else ""
        answer = (
            f"{commodity_name}{state_part} ke liye fresh Agmarknet record nahi mila. "
            f"Current bhav eNAM par verify karein: {ENAM_LIVE_PRICE_URL}"
            if farmer_hindi
            else (
                f"I could not find a fresh Agmarknet record for {commodity_name}{state_part}. "
                f"Please verify on eNAM: {ENAM_LIVE_PRICE_URL}"
            )
        )
        return _base_dynamic_response(
            reason="mandi_price_live_data",
            answer=answer,
            sources=_mandi_sources("Agmarknet returned no matching records."),
            live_status="unavailable_no_records",
            provider="data.gov.in_agmarknet",
            live_data={"commodity": commodity_name, "state": state_name or ""},
        )

    top = records[0]
    market_name = top.get("market") or "reported market"
    district_name = top.get("district") or ""
    state_reported = top.get("state") or state_name or ""
    date = top.get("arrival_date") or top.get("date") or "latest available date"
    modal_price = _format_price(top.get("modal_price"))
    min_price = _format_price(top.get("min_price"))
    max_price = _format_price(top.get("max_price"))
    answer = (
        (
            f"Agmarknet ke hisaab se {commodity_name} ka latest bhav: {market_name}"
            f"{', ' + district_name if district_name else ''}"
            f"{', ' + state_reported if state_reported else ''} mein modal price "
            f"{modal_price}/quintal tha ({date}). Range: {min_price}–{max_price}/quintal. "
            "Bechne se pehle mandi/eNAM par verify karein, kyunki bhav din bhar badal sakta hai."
        )
        if farmer_hindi
        else (
            f"Latest available {commodity_name} price from Agmarknet: {market_name}"
            f"{', ' + district_name if district_name else ''}"
            f"{', ' + state_reported if state_reported else ''} reported modal price "
            f"{modal_price}/quintal on {date}. Range: {min_price}–{max_price}/quintal. "
            "Verify on the mandi/eNAM portal before selling because prices change during the day."
        )
    )
    return _base_dynamic_response(
        reason="mandi_price_live_data",
        answer=answer,
        sources=_mandi_sources("Live mandi price summary fetched from the Agmarknet API."),
        live_status="success",
        provider="data.gov.in_agmarknet",
        live_data={
            "commodity": commodity_name,
            "state": state_reported,
            "district": district_name,
            "market": market_name,
            "arrival_date": date,
            "modal_price": top.get("modal_price"),
            "min_price": top.get("min_price"),
            "max_price": top.get("max_price"),
            "records_returned": len(records),
        },
    )


def _location_from_text(question: str, explicit_location: Optional[str], explicit_state: Optional[str]) -> Optional[tuple[float, float, str]]:
    if explicit_location:
        key = explicit_location.strip().lower()
        if key in LOCATION_COORDS:
            return LOCATION_COORDS[key]
        return _geocode_location(explicit_location)

    lowered = question.lower()
    for marker, coords in LOCATION_COORDS.items():
        if re.search(rf"\b{re.escape(marker)}\b", lowered):
            return coords

    state_name = parse_state(question, explicit_state)
    if state_name:
        return STATE_CAPITAL_COORDS.get(state_name.lower())
    return None


def _geocode_location(location: str) -> Optional[tuple[float, float, str]]:
    try:
        payload = _request_json(
            OPEN_METEO_GEOCODE_URL,
            {"name": location, "count": 1, "language": "en", "format": "json"},
            timeout=8,
        )
    except Exception:
        return None
    results = payload.get("results") or []
    if not results:
        return None
    top = results[0]
    return float(top["latitude"]), float(top["longitude"]), str(top.get("name") or location)


def _weather_sources(text: str = "Current weather should be checked from live forecast data and official advisories.") -> list[dict[str, Any]]:
    return [
        {
            "display": "Open-Meteo Forecast API",
            "url": OPEN_METEO_FORECAST_URL,
            "similarity": None,
            "category": "weather",
            "state": "global",
            "source": "live_api",
            "doc_type": "Live API",
            "text": text,
        },
        {
            "display": "India Meteorological Department",
            "url": IMD_URL,
            "similarity": None,
            "category": "weather",
            "state": "india",
            "source": "official_portal",
            "doc_type": "Live Portal",
            "text": "Use IMD or local agri advisory for official weather verification.",
        },
    ]


def get_weather_forecast(
    question: str,
    *,
    location: Optional[str] = None,
    state: Optional[str] = None,
    answer_language: Optional[str] = None,
) -> dict[str, Any]:
    resolved = _location_from_text(question, location, state)
    farmer_hindi = _is_farmer_hindi(question, answer_language)
    if not resolved:
        answer = (
            "Mujhe aapka village/city ya district chahiye. Location milte hi main "
            "live weather forecast check karke bataunga ki spraying avoid karni chahiye "
            f"ya safe hai. Official verification ke liye IMD/Mausam bhi dekhein: {IMD_URL}"
            if farmer_hindi
            else (
                "Weather and spraying advice depends on your exact location. Tell me your "
                "village/city or district, and verify official advisories on IMD/Mausam "
                f"before spraying: {IMD_URL}"
            )
        )
        return _base_dynamic_response(
            reason="weather_live_data",
            answer=answer,
            sources=_weather_sources("A location is required before fetching a local forecast."),
            live_status="needs_more_input",
            provider="open_meteo_with_imd_verification",
        )

    latitude, longitude, place = resolved
    try:
        payload = _request_json(
            OPEN_METEO_FORECAST_URL,
            {
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,precipitation,wind_speed_10m",
                "daily": "precipitation_probability_max,precipitation_sum",
                "forecast_days": 3,
                "timezone": "auto",
            },
        )
    except Exception as exc:
        safe_error = _sanitize_live_error(exc)
        answer = (
            f"{place} ka live forecast abhi fetch nahi ho paya ({safe_error}). "
            f"Spraying se pehle IMD/Mausam ya local agriculture advisory check karein: {IMD_URL}"
            if farmer_hindi
            else (
                f"I could not fetch the live forecast for {place} right now "
                f"({safe_error}). Please check IMD/Mausam or your local agriculture "
                f"advisory before spraying: {IMD_URL}"
            )
        )
        return _base_dynamic_response(
            reason="weather_live_data",
            answer=answer,
            sources=_weather_sources("Live weather request failed; official portal fallback is provided."),
            live_status="unavailable_api_error",
            provider="open_meteo_with_imd_verification",
            live_data={"location": place, "latitude": latitude, "longitude": longitude},
        )

    current = payload.get("current") or {}
    daily = payload.get("daily") or {}
    dates = daily.get("time") or []
    rain_probability = daily.get("precipitation_probability_max") or []
    rain_sum = daily.get("precipitation_sum") or []
    today_probability = rain_probability[0] if rain_probability else None
    tomorrow_probability = rain_probability[1] if len(rain_probability) > 1 else None
    today_rain = rain_sum[0] if rain_sum else None
    tomorrow_rain = rain_sum[1] if len(rain_sum) > 1 else None
    temp = current.get("temperature_2m")
    wind = current.get("wind_speed_10m")
    current_rain = current.get("precipitation")

    rain_risk = (tomorrow_probability or 0) >= 50 or (today_probability or 0) >= 50
    wind_risk = (wind or 0) >= 15
    spray_caution = (
        (
            "Abhi spraying avoid karein jab tak rain risk kam na ho aur hawa shaant na ho."
            if farmer_hindi
            else "Avoid spraying until the rain risk drops and wind is calm."
        )
        if rain_risk or wind_risk
        else (
            "Spraying possible lag rahi hai, lekin chemical apply karne se pehle local advisory confirm karein."
            if farmer_hindi
            else "Spraying may be possible, but confirm locally before applying chemicals."
        )
    )
    answer = (
        (
            f"{place} ka live forecast: abhi temperature {temp if temp is not None else 'reported nahi hai'}°C, "
            f"rain {current_rain if current_rain is not None else 'reported nahi hai'} mm, "
            f"wind {wind if wind is not None else 'reported nahi hai'} km/h. "
            f"Rain chance: aaj {today_probability if today_probability is not None else 'reported nahi hai'}%, "
            f"kal {tomorrow_probability if tomorrow_probability is not None else 'reported nahi hai'}%. "
            f"Expected rain: aaj {today_rain if today_rain is not None else 'reported nahi hai'} mm, "
            f"kal {tomorrow_rain if tomorrow_rain is not None else 'reported nahi hai'} mm. "
            f"{spray_caution} Spraying se pehle IMD/local advisory verify karein."
        )
        if farmer_hindi
        else (
            f"Live forecast for {place}: current temperature {temp if temp is not None else 'not reported'}°C, "
            f"current rain {current_rain if current_rain is not None else 'not reported'} mm, "
            f"wind {wind if wind is not None else 'not reported'} km/h. "
            f"Rain chance: today {today_probability if today_probability is not None else 'not reported'}%, "
            f"tomorrow {tomorrow_probability if tomorrow_probability is not None else 'not reported'}%. "
            f"Expected rain: today {today_rain if today_rain is not None else 'not reported'} mm, "
            f"tomorrow {tomorrow_rain if tomorrow_rain is not None else 'not reported'} mm. "
            f"{spray_caution} Verify with IMD/local advisory before spraying."
        )
    )
    return _base_dynamic_response(
        reason="weather_live_data",
        answer=answer,
        sources=_weather_sources("Live local forecast fetched from Open-Meteo; IMD is provided for official verification."),
        live_status="success",
        provider="open_meteo_with_imd_verification",
        live_data={
            "location": place,
            "latitude": latitude,
            "longitude": longitude,
            "current_temperature_c": temp,
            "current_precipitation_mm": current_rain,
            "current_wind_kmh": wind,
            "daily_dates": dates[:3],
            "rain_probability_max_percent": rain_probability[:3],
            "rain_sum_mm": rain_sum[:3],
        },
    )


def live_config_status() -> dict[str, Any]:
    return {
        "mandi_provider": "agmarknet.gov.in" if os.environ.get("MANDI_PRIMARY_PROVIDER") == "agmarknet_public" else "data.gov.in_agmarknet",
        "mandi_api_configured": os.environ.get("MANDI_PRIMARY_PROVIDER") == "agmarknet_public" or bool(os.environ.get("DATA_GOV_IN_API_KEY") or os.environ.get("AGMARKNET_API_KEY")),
        "weather_provider": "open_meteo_with_imd_verification",
        "weather_api_configured": True,
    }
