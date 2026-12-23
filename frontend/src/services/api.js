const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

async function requestJson(path) {
  const response = await fetch(`${API_BASE}${path}`);
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const message =
      (payload && payload.detail) ||
      `Request failed with HTTP ${response.status}`;
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return payload;
}

export async function fetchSeedCities() {
  return requestJson("/api/cities");
}

export async function fetchCityWeather(city) {
  const trimmed = city.trim();
  if (!trimmed) {
    throw new Error("Please enter a city name.");
  }
  return requestJson(`/api/weather/${encodeURIComponent(trimmed)}`);
}

export async function fetchModelMetadata() {
  return requestJson("/api/models/metadata");
}
