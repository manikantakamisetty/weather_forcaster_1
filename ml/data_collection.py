"""Phase 2: Historical hourly weather data collection using the Open-Meteo Archive API."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from backend.config import SeedCity
from ml.config import (
    ALL_SEED_CITIES,
    ARCHIVE_LAG_BUFFER_DAYS,
    DATA_RAW_DIR,
    DEFAULT_START_DATE,
    HOURLY_VARIABLES,
    OPEN_METEO_ARCHIVE_URL,
)


@dataclass(frozen=True)
class CityCollectionSummary:
    """Metadata summary recorded for each downloaded city dataset."""

    city: str
    state: str
    requested_latitude: float
    requested_longitude: float
    resolved_latitude: float
    resolved_longitude: float
    elevation_m: float
    timezone: str
    start_date: str
    end_date: str
    row_count: int
    csv_path: str


def city_to_slug(city_name: str) -> str:
    """Convert a city name to a safe lowercase filename slug."""
    return "_".join(city_name.strip().lower().split())


def default_end_date(reference_date: date | None = None) -> str:
    """Return an archive-safe end date accounting for Open-Meteo ERA5 reanalysis lag."""
    today = reference_date or datetime.now(timezone.utc).date()
    return (today - timedelta(days=ARCHIVE_LAG_BUFFER_DAYS)).isoformat()


def parse_open_meteo_archive_payload(
    city: SeedCity,
    payload: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert raw Open-Meteo hourly JSON payload into a clean tabular DataFrame."""
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError(f"Open-Meteo response for '{city.name}' is missing 'hourly.time'.")

    df = pd.DataFrame(hourly)
    df = df.rename(columns={"time": "timestamp"})
    df.insert(0, "city", city.name)
    df.insert(1, "state", city.state)

    resolved_lat = float(payload.get("latitude", city.latitude))
    resolved_lon = float(payload.get("longitude", city.longitude))
    elevation_m = float(payload.get("elevation", 0.0))
    tz_name = str(payload.get("timezone", "UTC"))

    df["latitude"] = resolved_lat
    df["longitude"] = resolved_lon
    df["elevation_m"] = elevation_m
    df["timezone"] = tz_name

    meta = {
        "resolved_latitude": resolved_lat,
        "resolved_longitude": resolved_lon,
        "elevation_m": elevation_m,
        "timezone": tz_name,
    }
    return df, meta


def fetch_city_history(
    client: httpx.Client,
    city: SeedCity,
    start_date: str,
    end_date: str,
    max_retries: int = 3,
    retry_delay_seconds: float = 2.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download hourly historical weather for a single city with retries on transient errors."""
    params: dict[str, str | float] = {
        "latitude": city.latitude,
        "longitude": city.longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "auto",
    }

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=45.0)
            if response.status_code in {429, 500, 502, 503, 504} and attempt < max_retries:
                time.sleep(retry_delay_seconds * attempt)
                continue
            response.raise_for_status()
            payload = response.json()
            return parse_open_meteo_archive_payload(city, payload)
        except (httpx.HTTPError, ValueError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(retry_delay_seconds * attempt)

    raise RuntimeError(
        f"Failed to download historical weather for '{city.name}' after {max_retries} attempts: {last_error}"
    ) from last_error


def collect_historical_datasets(
    cities: tuple[SeedCity, ...] = ALL_SEED_CITIES,
    start_date: str = DEFAULT_START_DATE,
    end_date: str | None = None,
    output_dir: Path = DATA_RAW_DIR,
    http_client: httpx.Client | None = None,
    polite_delay_seconds: float = 0.5,
) -> list[CityCollectionSummary]:
    """Fetch and persist historical hourly CSVs and a collection manifest for all cities."""
    resolved_end_date = end_date or default_end_date()
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[CityCollectionSummary] = []
    frames: list[pd.DataFrame] = []

    owns_client = http_client is None
    client = http_client or httpx.Client()
    try:
        for index, city in enumerate(cities):
            df, meta = fetch_city_history(
                client=client,
                city=city,
                start_date=start_date,
                end_date=resolved_end_date,
            )
            csv_path = output_dir / f"{city_to_slug(city.name)}.csv"
            df.to_csv(csv_path, index=False)
            frames.append(df)

            summaries.append(
                CityCollectionSummary(
                    city=city.name,
                    state=city.state,
                    requested_latitude=city.latitude,
                    requested_longitude=city.longitude,
                    resolved_latitude=float(meta["resolved_latitude"]),
                    resolved_longitude=float(meta["resolved_longitude"]),
                    elevation_m=float(meta["elevation_m"]),
                    timezone=str(meta["timezone"]),
                    start_date=start_date,
                    end_date=resolved_end_date,
                    row_count=len(df),
                    csv_path=str(csv_path),
                )
            )
            if polite_delay_seconds > 0 and index < len(cities) - 1:
                time.sleep(polite_delay_seconds)
    finally:
        if owns_client:
            client.close()

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined.to_csv(output_dir / "all_cities_raw.csv", index=False)

    manifest = {
        "source": OPEN_METEO_ARCHIVE_URL,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "start_date": start_date,
        "end_date": resolved_end_date,
        "variables": list(HOURLY_VARIABLES),
        "cities": [asdict(item) for item in summaries],
    }
    (output_dir / "collection_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return summaries


def main() -> None:
    """CLI entrypoint for Phase 2 historical dataset creation."""
    parser = argparse.ArgumentParser(description="Collect historical weather data from Open-Meteo.")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="YYYY-MM-DD start date.")
    parser.add_argument("--end-date", default=None, help="YYYY-MM-DD end date (default: 7 days ago).")
    args = parser.parse_args()

    summaries = collect_historical_datasets(start_date=args.start_date, end_date=args.end_date)
    for item in summaries:
        print(
            f"[OK] {item.city}: {item.row_count} rows "
            f"({item.start_date} to {item.end_date}, tz={item.timezone})"
        )


if __name__ == "__main__":
    main()
