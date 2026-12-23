import React from "react";

export default function CurrentWeatherCard({ location, observation, cached }) {
  if (!observation || !location) return null;

  const locationSubtitle = [location.region, location.country]
    .filter(Boolean)
    .join(", ");

  return (
    <article className="card current-card">
      <div className="card-header">
        <div>
          <span className="badge badge-observed">Actual Observation • wttr.in</span>
          <h2 className="city-title">{location.name}</h2>
          {locationSubtitle && <p className="city-subtitle">{locationSubtitle}</p>}
        </div>
        <div className="obs-meta">
          {observation.observation_time && (
            <span className="meta-text">Obs: {observation.observation_time} UTC</span>
          )}
          {cached && <span className="meta-pill">Cached</span>}
        </div>
      </div>

      <div className="temp-hero">
        <span className="temp-main">{observation.temperature_c.toFixed(1)}°C</span>
        <div className="temp-details">
          <span className="condition-text">{observation.condition}</span>
          <span className="feels-like">
            Feels like {observation.feels_like_c.toFixed(1)}°C
          </span>
        </div>
      </div>

      <div className="metrics-grid">
        <div className="metric-box">
          <span className="metric-label">Humidity</span>
          <span className="metric-value">{observation.humidity_pct}%</span>
        </div>
        <div className="metric-box">
          <span className="metric-label">Wind</span>
          <span className="metric-value">
            {observation.wind_speed_kmph} km/h{" "}
            <small>{observation.wind_direction}</small>
          </span>
        </div>
        <div className="metric-box">
          <span className="metric-label">Pressure</span>
          <span className="metric-value">{observation.pressure_hpa} hPa</span>
        </div>
        <div className="metric-box">
          <span className="metric-label">Precipitation</span>
          <span className="metric-value">{observation.precip_mm} mm</span>
        </div>
      </div>
    </article>
  );
}
