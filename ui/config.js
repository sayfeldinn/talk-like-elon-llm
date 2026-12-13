/*
 * Application configuration.
 * Change API_BASE_URL here when switching from local development to Codespaces.
 */
export const APP_CONFIG = Object.freeze({
  API_BASE_URL: "http://localhost:8000",

  ENDPOINTS: Object.freeze({
    HEALTH: "/health",
    CHAT: "/chat",
  }),

  REQUEST: Object.freeze({
    DEFAULT_MAX_NEW_TOKENS: 256,
    MIN_MAX_NEW_TOKENS: 1,
    MAX_MAX_NEW_TOKENS: 512,
    DEFAULT_TEMPERATURE: 0.7,
    MIN_TEMPERATURE: 0,
    MAX_TEMPERATURE: 1.5,
    TEMPERATURE_STEP: 0.1,
    REQUEST_TIMEOUT_MS: 180000,
  }),

  UI: Object.freeze({
    QUESTION_MAX_LENGTH: 2000,
    HEALTH_CHECK_INTERVAL_MS: 30000,
  }),
});
