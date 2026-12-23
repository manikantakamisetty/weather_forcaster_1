import React from "react";

export default function AiForecastCards({ aiPrediction, aiStatus, apiForecast }) {
  const apiTomorrow = apiForecast && apiForecast.length > 1 ? apiForecast[1] : null;

  if (!aiPrediction) {
    return (
      <article className="card ai-card">
        <div className="card-header">
          <span className="badge badge-ai">AI Forecast • ML Pipeline</span>
        </div>
        <p className="empty-state">
          AI predictions are currently unavailable ({aiStatus || "unavailable"}).
          Real-time observations and wttr.in API forecasts remain active.
        </p>
      </article>
    );
  }

  const rainPct = Math.round(aiPrediction.rain_probability * 100);
  const hourlyTemps = (aiPrediction.next_24h_hourly || []).map((p) => p.predicted_temp_c);
  const next24Avg =
    hourlyTemps.length > 0
      ? (hourlyTemps.reduce((acc, v) => acc + v, 0) / hourlyTemps.length).toFixed(1)
      : "—";

  const hourlyMae = aiPrediction.test_metrics?.hourly_temp?.mae;
  const rainF1 = aiPrediction.test_metrics?.rainfall?.f1;

  return (
    <article className="card ai-card">
      <div className="card-header">
        <div>
          <span className="badge badge-ai">AI Forecast • Trained ML Models</span>
          <h3 className="section-title">Next 24h & Tomorrow Outlook</h3>
        </div>
        <span className="meta-text">Anchor: {aiPrediction.anchor_timestamp.replace("T", " ")}</span>
      </div>

      <div className="ai-grid">
        <div className="ai-stat-box">
          <span className="metric-label">AI Tomorrow Min / Max</span>
          <span className="ai-stat-value">
            {aiPrediction.tomorrow_min_temp_c.toFixed(1)}° /{" "}
            {aiPrediction.tomorrow_max_temp_c.toFixed(1)}°C
          </span>
          {apiTomorrow && (
            <span className="compare-note">
              wttr.in API tomorrow: {apiTomorrow.min_temp_c}° / {apiTomorrow.max_temp_c}°C
            </span>
          )}
        </div>

        <div className="ai-stat-box">
          <span className="metric-label">Next 24h Mean Temp</span>
          <span className="ai-stat-value">{next24Avg}°C</span>
          <span className="compare-note">
            Model: {aiPrediction.models_used?.hourly_temp || "ml"}
            {hourlyMae != null ? ` (Test MAE: ${hourlyMae.toFixed(2)}°C)` : ""}
          </span>
        </div>

        <div className="ai-stat-box rain-box">
          <span className="metric-label">Tomorrow Rainfall Prediction</span>
          <div className="rain-row">
            <span
              className={`rain-pill ${
                aiPrediction.rain_likely ? "rain-yes" : "rain-no"
              }`}
            >
              {aiPrediction.rain_label}
            </span>
            <span className="rain-prob">{rainPct}% prob</span>
          </div>
          <div className="prob-bar-track" aria-hidden="true">
            <div
              className={`prob-bar-fill ${aiPrediction.rain_likely ? "rain-yes" : ""}`}
              style={{ width: `${rainPct}%` }}
            />
          </div>
          <span className="compare-note">
            Threshold: ≥{aiPrediction.rain_threshold_mm} mm/24h •{" "}
            {aiPrediction.models_used?.rainfall || "ml"}
            {rainF1 != null ? ` (Test F1: ${rainF1.toFixed(2)})` : ""}
          </span>
        </div>
      </div>
    </article>
  );
}
