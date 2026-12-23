import React from "react";
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export default function HumidityRainChart({ apiForecast, aiPrediction }) {
  const slots = (apiForecast || [])
    .slice(0, 2)
    .flatMap((day) => day.hourly || [])
    .map((slot) => ({
      label: `${slot.date.slice(5)} ${slot.time_label}`,
      humidity: slot.humidity_pct,
      rainChance: slot.chance_of_rain_pct,
    }));

  const aiRainPct =
    aiPrediction && typeof aiPrediction.rain_probability === "number"
      ? Math.round(aiPrediction.rain_probability * 100)
      : null;

  return (
    <article className="card chart-card">
      <div className="card-header">
        <div>
          <h3 className="section-title">Humidity & Rainfall Outlook</h3>
          <p className="chart-subtitle">
            wttr.in 3-hourly humidity & rain chance vs. AI next-24h rain probability
          </p>
        </div>
      </div>

      {slots.length === 0 ? (
        <p className="empty-state">No humidity or rainfall forecast slots available.</p>
      ) : (
        <div className="chart-wrapper">
          <ResponsiveContainer width="100%" height={290}>
            <ComposedChart data={slots} margin={{ top: 10, right: 16, left: -10, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#475569" }} minTickGap={22} />
              <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 12, fill: "#475569" }} />
              <Tooltip formatter={(value, name) => [`${value}%`, name]} />
              <Legend />
              <Bar
                dataKey="rainChance"
                name="wttr.in Rain Chance (%)"
                fill="#93c5fd"
                radius={[4, 4, 0, 0]}
              />
              <Line
                type="monotone"
                dataKey="humidity"
                name="Humidity (%)"
                stroke="#0f766e"
                strokeWidth={2.2}
                dot={{ r: 2.5 }}
              />
              {aiRainPct !== null && (
                <ReferenceLine
                  y={aiRainPct}
                  stroke="#7c3aed"
                  strokeDasharray="4 4"
                  label={{
                    value: `AI Rain Prob: ${aiRainPct}%`,
                    position: "insideTopRight",
                    fill: "#7c3aed",
                    fontSize: 12,
                  }}
                />
              )}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      )}
    </article>
  );
}
