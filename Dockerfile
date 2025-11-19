FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libmagic1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install -U pip && pip install -r requirements.txt
COPY src ./src
COPY devops ./devops
COPY data ./data
COPY .env.example ./.env
CMD ["python","-m","src.cli.run_pipeline"]
