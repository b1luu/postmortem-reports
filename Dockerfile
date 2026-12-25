FROM python:3.12-slim

WORKDIR /srv
ENV PYTHONUNBUFFERED=1 POSTMORTEM_DB_PATH=/data/postmortems.db

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY samples ./samples
RUN useradd --system app && mkdir /data && chown app /data
USER app
VOLUME /data
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]

# One worker only: startup marks every pending run as interrupted, so a second
# worker starting up would fail runs the first one is still working on.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
