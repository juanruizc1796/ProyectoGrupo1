FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir mlflow boto3 pymysql

EXPOSE 5050

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5050", "--backend-store-uri", "mysql+pymysql://mlflow:mlflow@mysql:3306/mlflow", "--default-artifact-root", "s3://mlflow/", "--serve-artifacts"]

