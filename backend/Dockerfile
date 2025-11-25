FROM python:3.10-slim

WORKDIR /app
COPY app /app/app
# copy optional model if you want container to include it
# COPY model /app/model

RUN apt-get update && apt-get install -y build-essential libmysqlclient-dev default-libmysqlclient-dev --no-install-recommends \
  && pip install --no-cache-dir fastapi uvicorn sqlalchemy pymysql tensorflow joblib pandas numpy

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]