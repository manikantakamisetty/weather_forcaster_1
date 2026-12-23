import React, { useState } from "react";

const FALLBACK_CITIES = [
  "Delhi",
  "Mumbai",
  "Bengaluru",
  "Chennai",
  "Kolkata",
  "Hyderabad",
  "Pune",
  "Ahmedabad",
];

export default function SearchBar({
  cities,
  activeCity,
  loading,
  onSearch,
}) {
  const [query, setQuery] = useState(activeCity || "Bengaluru");

  const handleSubmit = (event) => {
    event.preventDefault();
    if (!query.trim() || loading) return;
    onSearch(query.trim());
  };

  const quickCities =
    cities && cities.length > 0 ? cities.map((c) => c.name) : FALLBACK_CITIES;

  return (
    <section className="search-section">
      <form className="search-form" onSubmit={handleSubmit}>
        <input
          type="text"
          className="search-input"
          placeholder="Search any Indian or global city (e.g. Bengaluru, Tokyo, London)..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="City name"
        />
        <button type="submit" className="search-btn" disabled={loading || !query.trim()}>
          {loading ? "Loading..." : "Get Forecast"}
        </button>
      </form>

      <div className="city-chips" aria-label="Major Indian cities">
        {quickCities.map((cityName) => {
          const isActive =
            activeCity && activeCity.toLowerCase() === cityName.toLowerCase();
          return (
            <button
              key={cityName}
              type="button"
              className={`city-chip ${isActive ? "active" : ""}`}
              disabled={loading}
              onClick={() => {
                setQuery(cityName);
                onSearch(cityName);
              }}
            >
              {cityName}
            </button>
          );
        })}
      </div>
    </section>
  );
}
