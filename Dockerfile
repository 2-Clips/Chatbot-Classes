# syntax=docker/dockerfile:1
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Faster rebuilds: copy requirements first and install deps
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# Copy source (keep path structure)
COPY . /app/Chatbot-Classes

# Ensure runtime dirs exist
RUN mkdir -p /app/Chatbot-Classes/documents /app/Chatbot-Classes/chroma_collections

EXPOSE 8000

# Start FastAPI
CMD ["uvicorn", "app:app", "--app-dir", "Chatbot-Classes", "--host", "0.0.0.0", "--port", "8000"]
