FROM python:3.12-slim
WORKDIR /app
COPY . .
EXPOSE 8090
CMD ["python3", "-m", "jabar.cli", "serve", "--port", "8090"]
