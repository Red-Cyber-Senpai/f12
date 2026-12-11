from unittest.mock import MagicMock, patch
import pandas as pd

from src.signals.providers import (
    ECUADOR_CITY_COORDS,
    OpenMeteoWeatherProvider,
    ProviderMetadata,
)


def test_provider_metadata_to_dict():
    meta = ProviderMetadata(
        provider="open_meteo_weather",
        source_type="real_historical_api",
        status="available_cached",
        rows=10,
        start_date="2017-01-01",
        end_date="2017-01-10",
        updated_at="2026-01-01T00:00:00Z",
    )
    d = meta.to_dict()
    assert d["provider"] == "open_meteo_weather"
    assert d["rows"] == 10


def test_open_meteo_weather_provider_uses_cache(tmp_path):
    cache_path = tmp_path / "weather.parquet"
    rows = [
        {"city": city, "date": "2017-01-01", "temp_mean": 20.0, "precipitation_sum": 1.0}
        for city in ECUADOR_CITY_COORDS
    ]
    pd.DataFrame(rows).to_parquet(cache_path, index=False)

    provider = OpenMeteoWeatherProvider(cache_path=cache_path)
    df, meta = provider.fetch("2017-01-01", "2017-01-01", force_refresh=False)
    assert not df.empty
    assert meta.status == "available_cached"
    assert meta.rows == len(ECUADOR_CITY_COORDS)


def test_open_meteo_weather_provider_handles_network_error(tmp_path):
    cache_path = tmp_path / "missing_weather.parquet"
    provider = OpenMeteoWeatherProvider(cache_path=cache_path)
    with patch("src.signals.providers.requests.get", side_effect=RuntimeError("offline")):
        df, meta = provider.fetch("2017-01-01", "2017-01-02", force_refresh=True)
    assert df.empty
    assert meta.rows == 0
