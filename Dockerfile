FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.cache/huggingface

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY api/ api/
COPY model/best_model/config.json model/best_model/
COPY model/best_model/model.safetensors model/best_model/
COPY model/best_model/tokenizer.json model/best_model/
COPY model/best_model/tokenizer_config.json model/best_model/
COPY model/best_model/special_tokens_map.json model/best_model/
COPY model/best_model/vocab.txt model/best_model/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
