import { APP_CONFIG } from "./config.js";
import { ApiClient } from "./api.js";
import { DemoUI } from "./ui.js";

/**
 * Application controller.
 * Connects UI events to the API client and coordinates the page state.
 */
class TalkLikeElonApp {
  constructor() {
    this.api = new ApiClient();
    this.ui = new DemoUI();
    this.healthTimer = null;
  }

  init() {
    this.bindEvents();
    this.ui.updateQuestionCount(APP_CONFIG.UI.QUESTION_MAX_LENGTH);
    this.ui.updateSettingsValues();
    this.checkApiHealth();
    this.startHealthPolling();
  }

  bindEvents() {
    const { form, question, maxTokens, temperature } = this.ui.elements;

    form.addEventListener("submit", (event) => this.handleSubmit(event));

    question.addEventListener("input", () => {
      this.ui.updateQuestionCount(APP_CONFIG.UI.QUESTION_MAX_LENGTH);
    });

    maxTokens.addEventListener("input", () => this.ui.updateSettingsValues());
    temperature.addEventListener("input", () => this.ui.updateSettingsValues());
  }

  async handleSubmit(event) {
    event.preventDefault();

    const question = this.ui.getQuestion();
    if (!question) {
      this.ui.showError("Please enter a question before generating an answer.", "Question required");
      this.ui.focusQuestion();
      return;
    }

    if (question.length > APP_CONFIG.UI.QUESTION_MAX_LENGTH) {
      this.ui.showError(
        `Your question must be no longer than ${APP_CONFIG.UI.QUESTION_MAX_LENGTH} characters.`,
        "Question is too long"
      );
      return;
    }

    const settings = this.ui.getGenerationSettings();
    this.ui.setLoading(true);

    try {
      const result = await this.api.sendQuestion({
        question,
        ...settings,
      });

      this.ui.showAnswer(result.answer, result.latency_ms);
      this.checkApiHealth();
    } catch (error) {
      this.ui.showError(error.message);
      this.setOfflineStatusIfConnectionError(error);
    } finally {
      this.ui.setLoading(false);
    }
  }

  async checkApiHealth() {
    try {
      const health = await this.api.checkHealth();

      if (health.status === "ok") {
        this.ui.setApiStatus("online", "API connected");
      } else {
        this.ui.setApiStatus("checking", "Model loading");
      }
    } catch {
      this.ui.setApiStatus("offline", "API unavailable");
    }
  }

  startHealthPolling() {
    this.healthTimer = window.setInterval(
      () => this.checkApiHealth(),
      APP_CONFIG.UI.HEALTH_CHECK_INTERVAL_MS
    );
  }

  setOfflineStatusIfConnectionError(error) {
    if (
      error.message.includes("Cannot reach the API") ||
      error.message.includes("timed out")
    ) {
      this.ui.setApiStatus("offline", "API unavailable");
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const app = new TalkLikeElonApp();
  app.init();
});
