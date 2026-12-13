# Talk Like Elon — UI

A lightweight project-demo interface built with HTML, CSS, and vanilla JavaScript.

## Files

- `index.html` — page structure
- `styles.css` — layout, responsive design, and centralized design tokens
- `config.js` — API URL, endpoint paths, defaults, and UI settings
- `api.js` — HTTP requests and API error handling
- `ui.js` — DOM elements and presentation updates
- `app.js` — event handling and application flow

## Run locally

1. Start the FastAPI backend from the repository root:

   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

2. Open the repository in VS Code.
3. Install/use the **Live Server** extension.
4. Right-click `ui/index.html` and select **Open with Live Server**.

The default API URL is `http://localhost:8000`.

## Connect to Codespaces

When the UI is opened in a browser through Codespaces, update `API_BASE_URL` in `config.js`
to the public forwarded URL for port 8000. Keep the URL in this one location.

Example:

```js
API_BASE_URL: "https://YOUR-CODESPACE-8000.app.github.dev",
```

Use your actual forwarded URL; do not copy the example literally.

## Configuration

All API and request defaults are centralized in `config.js`.
The visual palette, typography, spacing, and component radii are centralized as CSS variables
at the top of `styles.css`.

## API behavior

- `GET /health` updates the API status indicator.
- `POST /chat` sends `question`, `max_new_tokens`, and `temperature`.
- The response answer and `latency_ms` are displayed in the result panel.
- API validation errors and connection failures are shown in the interface.
