# Render deployment

The Render service uses a lightweight ONNX MiniLM encoder and an in-memory cosine index of the extended policy. The local LangChain/Chroma workflow remains available separately. The deployment rebuilds its index at startup from the bundled PDF, so no persistent disk is required.

## Deploy from GitHub

1. In Render, choose New > Blueprint and connect this repository.
2. Review the free plan and supply secret values for GROQ_API_KEY and COPILOT_API_KEY. Use a long random value for the latter. Never commit either value.
3. Deploy. The build downloads the public MiniLM ONNX model from Hugging Face.
4. Open the service's /health or /docs URL. For POST /ask, use the X-API-Key header with your COPILOT_API_KEY.

## Local deployment test

Use a Python 3.11 environment with requirements-render.txt installed, then run:

    python -m app.download_model
    $env:GROQ_API_KEY = "your-groq-key"
    $env:COPILOT_API_KEY = "your-long-random-key"
    python -m uvicorn app.render_api:app --port 8000

POST JSON such as {"question":"Who approves a USD 60,000 purchase?"} to /ask with the X-API-Key header. Keep secrets out of shell history on shared computers.

Render free instances may sleep and have limited memory. Deployment has not been load tested. The API key protects generation access, but a shared key is intended for a small demo. Add per-user authentication and rate limiting before broader use.
