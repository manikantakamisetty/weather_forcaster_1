import React, { useCallback, useEffect, useState } from "react";
import AiForecastCards from "../components/AiForecastCards";
import CurrentWeatherCard from "../components/CurrentWeatherCard";
import HumidityRainChart from "../components/HumidityRainChart";
import SearchBar from "../components/SearchBar";
import TemperatureChart from "../components/TemperatureChart";
import { fetchCityWeather, fetchSeedCities } from "../services/api";

export default function Dashboard() {
  const [cities, setCities] = useState([]);
  const [activeCity, setActiveCity] = useState("Bengaluru");
  const [weather, setWeather] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadCity = useCallback(async (cityName) => {
    setLoading(true);
    setError("");
    setActiveCity(cityName);
    try {
      const data = await fetchCityWeather(cityName);
      setWeather(data);
    } catch (err) {
      setError(err.message || "Failed to load weather data.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchSeedCities()
      .then((list) => setCities(list))
      .catch(() => setCities([]));
    loadCity("Bengaluru");
  }, [loadCity]);

  return (
    <main className="dashboard-container">
      <header className="top-header">
        <div>
          <h1 className="app-title">AI Weather Forecaster</h1>
          <p className="app-subtitle">
            Real-time weather via wttr.in paired with ML predictions trained on historical hourly data
          </p>
        </div>
      </header>

      <SearchBar
        cities={cities}
        activeCity={activeCity}
        loading={loading}
        onSearch={loadCity}
      />

      {error && (
        <div className="error-banner" role="alert">
          <strong>Unable to fetch forecast:</strong> {error}
        </div>
      )}

      {loading && !weather && (
        <div className="loading-card">Fetching live observations and running AI forecast...</div>
      )}

      {weather && (
        <>
          <section className="cards-grid">
            <CurrentWeatherCard
              location={weather.location}
              observation={weather.current_observation}
              cached={weather.cached}
            />
            <AiForecastCards
              aiPrediction={weather.ai_prediction}
              aiStatus={weather.ai_status}
              apiForecast={weather.api_forecast}
            />
          </section>

          <section className="charts-grid">
            <TemperatureChart
              currentObservation={weather.current_observation}
              apiForecast={weather.api_forecast}
              aiPrediction={weather.ai_prediction}
            />
            <HumidityRainChart
              apiForecast={weather.api_forecast}
              aiPrediction={weather.ai_prediction}
            />
          </section>
        </>
      )}
    </main>
  );
}
