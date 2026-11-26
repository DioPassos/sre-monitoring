FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/
COPY mlops/src/features.py ./mlops/src/features.py
COPY mlops/models/cpu_model.pkl mlops/models/model_info.json ./mlops/models/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
