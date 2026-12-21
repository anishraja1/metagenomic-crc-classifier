FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY prepare_dataset.py .
COPY decision_tree.py .
COPY random_forest.py .
COPY model.pkl .
COPY features.pkl .
COPY feature_importance.csv .
COPY plots/ plots/

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]