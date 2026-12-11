FROM python:3.9-slim

WORKDIR /app

RUN pip install numpy scikit-learn

COPY model.py .

ENTRYPOINT ["python", "model.py"]
