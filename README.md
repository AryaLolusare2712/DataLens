# DataLens – AI Analytics Dashboard (Python)

**Contributions welcome:** [Browse open issues](../../issues) · [Report a bug or suggest a feature](../../issues/new/choose). Please check for duplicates before opening an issue.

## Project contribution

Combines interactive analytics and Gemini-powered interpretation so non-specialists can turn datasets into understandable insights.

## Architecture

```mermaid
flowchart LR
  U[Analyst] --> S[Streamlit dashboard]
  S --> I[Data ingestion]
  I --> A[Analytics and visualisation]
  A --> G[Gemini insight generation]
  G --> O[Interactive dashboard insights]
```

A full-featured AI-powered data analytics dashboard built with **Streamlit** and **Gemini 2.5 Flash**.

## Screenshots

![DataLens Dashboard](docs/screenshots/datalens-dashboard.png)

## Live Demo
Link : https://datalens-d8jw93nquhuwgnanrrrfgu.streamlit.app/

## Features
-  **Upload** — drag & drop CSV/Excel files
-  **Overview** — KPI cards, dataset profile, column types
-  **Charts** — bar, line, area, pie charts with column selector
-  **Heatmap** — Pearson correlation heatmap
-  **AI Insights** — auto-generated stat cards per column
-  **Explorer** — searchable data table
-  **AI Chat** — chat with Gemini 2.5 about your data

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run datalens_app.py
```

### 3. Add your Gemini API key
- Get a free key from: https://aistudio.google.com/app/apikey
- Enter it in the **sidebar** of the app (GEMINI API KEY field)
- Or set it as an environment variable:
  ```bash
  export GOOGLE_API_KEY="AIza..."
  streamlit run datalens_app.py
  ```

## Model Used
**gemini-2.5-flash-preview-04-17** — Gemini 2.5 Flash (latest)

## License

This project is licensed under the [MIT License](LICENSE).
