import { APP_CONFIG } from "./config.js";

/**
 * Small API client. All HTTP communication lives in this module,
 * which makes endpoint changes and debugging easier.
 */
export class ApiClient {
  constructor(baseUrl = APP_CONFIG.API_BASE_URL) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
  }

  buildUrl(endpoint) {
    return `${this.baseUrl}${endpoint}`;
  }

  async request(endpoint, options = {}) {
    const controller = new AbortController();
    const timeoutId = window.setTimeout(
      () => controller.abort(),
      APP_CONFIG.REQUEST.REQUEST_TIMEOUT_MS
    );

    try {
      const response = await fetch(this.buildUrl(endpoint), {
        ...options,
        signal: controller.signal,
        headers: {
          Accept: "application/json",
          ...(options.body ? { "Content-Type": "application/json" } : {}),
          ...options.headers,
        },
      });

      const payload = await response.json().catch(() => ({}));

      if (!response.ok) {
        const detail = this.getErrorMessage(payload);
        throw new Error(`Request failed (${response.status}): ${detail}`);
      }

      return payload;
    } catch (error) {
      if (error.name === "AbortError") {
        throw new Error("The request timed out. The model may be taking longer than expected.");
      }

      if (error instanceof TypeError) {
        throw new Error(
          "Cannot reach the API. Check that the FastAPI server is running and that the API URL in config.js is correct."
        );
      }

      throw error;
    } finally {
      window.clearTimeout(timeoutId);
    }
  }

  getErrorMessage(payload) {
    if (typeof payload.detail === "string") return payload.detail;

    if (Array.isArray(payload.detail)) {
      return payload.detail
        .map((item) => item.msg || "Invalid request")
        .join("; ");
    }

    return "The server could not complete the request.";
  }

  async checkHealth() {
    return this.request(APP_CONFIG.ENDPOINTS.HEALTH);
  }

  async sendQuestion({ question, maxNewTokens, temperature }) {
    return this.request(APP_CONFIG.ENDPOINTS.CHAT, {
      method: "POST",
      body: JSON.stringify({
        question,
        max_new_tokens: maxNewTokens,
        temperature,
      }),
    });
  }
}
