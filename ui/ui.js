/**
 * DOM access and presentation functions.
 * This module does not make API requests or own application state.
 */
export class DemoUI {
  constructor() {
    this.elements = {
      form: document.querySelector("#chat-form"),
      question: document.querySelector("#question-input"),
      questionCount: document.querySelector("#question-count"),
      sendButton: document.querySelector("#send-button"),
      sendButtonLabel: document.querySelector("#send-button-label"),
      maxTokens: document.querySelector("#max-tokens"),
      maxTokensValue: document.querySelector("#max-tokens-value"),
      temperature: document.querySelector("#temperature"),
      temperatureValue: document.querySelector("#temperature-value"),
      apiStatus: document.querySelector("#api-status"),
      apiStatusText: document.querySelector("#api-status-text"),
      responseEmpty: document.querySelector("#response-empty"),
      responseLoading: document.querySelector("#response-loading"),
      responseContent: document.querySelector("#response-content"),
      answerText: document.querySelector("#answer-text"),
      latencyBadge: document.querySelector("#latency-badge"),
      responseError: document.querySelector("#response-error"),
      errorTitle: document.querySelector("#error-title"),
      errorMessage: document.querySelector("#error-message"),
    };
  }

  getQuestion() {
    return this.elements.question.value.trim();
  }

  getGenerationSettings() {
    return {
      maxNewTokens: Number(this.elements.maxTokens.value),
      temperature: Number(this.elements.temperature.value),
    };
  }

  updateQuestionCount(maxLength) {
    const count = this.elements.question.value.length;
    this.elements.questionCount.textContent = `${count} / ${maxLength} characters`;
  }

  updateSettingsValues() {
    this.elements.maxTokensValue.textContent = this.elements.maxTokens.value;
    this.elements.temperatureValue.textContent =
      Number(this.elements.temperature.value).toFixed(1);
  }

  setApiStatus(status, label) {
    this.elements.apiStatus.dataset.status = status;
    this.elements.apiStatusText.textContent = label;
  }

  setLoading(isLoading) {
    this.elements.sendButton.disabled = isLoading;
    this.elements.sendButtonLabel.textContent = isLoading
      ? "Generating..."
      : "Generate answer";

    if (isLoading) this.showOnly("loading");
  }

  showAnswer(answer, latencyMs) {
    this.showOnly("content");
    this.elements.answerText.textContent = answer;
    this.elements.latencyBadge.textContent = `${latencyMs.toLocaleString()} ms`;
  }

  showError(message, title = "Unable to generate an answer") {
    this.showOnly("error");
    this.elements.errorTitle.textContent = title;
    this.elements.errorMessage.textContent = message;
  }

  showEmpty() {
    this.showOnly("empty");
  }

  showOnly(view) {
    const views = {
      empty: this.elements.responseEmpty,
      loading: this.elements.responseLoading,
      content: this.elements.responseContent,
      error: this.elements.responseError,
    };

    Object.entries(views).forEach(([name, element]) => {
      element.classList.toggle("hidden", name !== view);
    });
  }

  focusQuestion() {
    this.elements.question.focus();
  }
}
