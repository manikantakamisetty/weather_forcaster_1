import React from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

function buildTemperatureSeries(currentObservation, apiForecast, aiPrediction) {
  const byIso = new Map();

  if (aiPrediction && aiPrediction.anchor_timestamp && currentObservation) {
    byIso.set(aiPrediction.anchor_timestamp, {
      datetimeIso: aiPrediction.anchor_timestamp,
      label: `Now (${aiPrediction.anchor_timestamp.slice(11, 16)})`,
      observedTemp: currentObservation.temperature_c,
      aiTemp: currentObservation.temperature_c,
      apiTemp: null,
    });
  }

  if (aiPrediction && Array.isArray(aiPrediction.next_24h_hourly)) {
    for (const point of aiPrediction.next_24h_hourly) {
      byIso.set(point.datetime_iso, {
        datetimeIso: point.datetime_iso,
        label: point.time_label,
        observedTemp: null,
        aiTemp: point.predicted_temp_c,
        apiTemp: null,
      });
    }
  }

  if (Array.isArray(apiForecast)) {
    const allApiSlots = apiForecast.flatMap((day) => day.hourly || []);
    for (const slot of allApiSlots) {
      if (byIso.has(slot.datetime_iso)) {
        const existing = byIso.get(slot.datetime_iso);
        existing.apiTemp = slot.temperature_c;
      } else if (!aiPrediction && byIso.size < 16) {
        byIso.set(slot.datetime_iso, {
          datetimeIso: slot.datetime_iso,
          label: `${slot.date.slice(5)} ${slot.time_label}`,
          observedTemp: null,
          aiTemp: null,
          apiTemp: slot.temperature_c,
        });
      }
    }
  }

  return Array.from(byIso.values()).sort((a, b) =>
    a.datetimeIso.localeCompare(b.datetimeIso)
  );
}

export default function TemperatureChart({
  currentObservation,
  apiForecast,
  aiPrediction,
}) {
  const data = buildTemperatureSeries(currentObservation, apiForecast, aiPrediction);

  return (
    <article className="card chart-card">
      <div className="card-header">
        <div>
          <h3 className="section-title">Next 24h Temperature Comparison</h3>
          <p className="chart-subtitle">
            Actual anchor vs. AI hourly ML predictions vs. wttr.in 3-hourly API forecast
          </p>
        </div>
      </div>

      {data.length === 0 ? (
        <p className="empty-state">No hourly temperature data available.</p>
      ) : (
        <div className="chart-wrapper">
          <ResponsiveContainer width="100%" height={290}>
            <LineChart data={data} margin={{ top: 10, right: 16, left: -10, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="label" tick={{ fontSize: 12, fill: "#475569" }} minTickGap={20} />
              <YAxis
                unit="°C"
                tick={{ fontSize: 12, fill: "#475569" }}
                domain={["auto", "auto"]}
              />
              <Tooltip
                formatter={(value, name) =>
                  value != null ? [`${Number(value).toFixed(1)} °C`, name] : ["—", name]
                }
              />
              <Legend />
              <Line
                type="monotone"
                dataKey="aiTemp"
                name="AI Predicted (°C)"
                stroke="#6366f1"
                strokeWidth={2.5}
                dot={{ r: 2.5 }}
                activeDot={{ r: 5 }}
              />
              <Line
                type="monotone"
                dataKey="apiTemp"
                name="wttr.in API Forecast (°C)"
                stroke="#0ea5e9"
                strokeWidth={2}
                strokeDasharray="5 4"
                connectNulls
                dot={{ r: 4 }}
              />
              <Line
                type="monotone"
                dataKey="observedTemp"
                name="Current Actual (°C)"
                stroke="#10b981"
                strokeWidth={0}
                dot={{ r: 6, fill: "#10b981" }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </article>
  );
}
