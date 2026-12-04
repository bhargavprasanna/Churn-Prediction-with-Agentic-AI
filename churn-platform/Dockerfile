
FROM python:3.11-slim

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/app app
COPY sample_data sample_data

ENV DATA_DIR=/srv/data
ENV SAMPLES_DIR=/srv/sample_data

VOLUME /srv/data

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
