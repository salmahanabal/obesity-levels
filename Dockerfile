# Image de l'API (et de l'interface). Les modèles doivent être entraînés avant la construction :
#   make data train evaluate
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libgomp : requis par LightGBM et scikit-learn
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md config.yaml ./
COPY src ./src
# Installation éditable : le code reste sous /app/src, donc RACINE (calculée depuis __file__)
# vaut /app et retrouve config.yaml, reports/, models/ et data/processed/.
RUN pip install -e .

COPY .streamlit ./.streamlit
COPY reports ./reports
COPY models ./models
COPY data/processed ./data/processed

# Utilisateur non-root
RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "obesity.api:app", "--host", "0.0.0.0", "--port", "8000"]
