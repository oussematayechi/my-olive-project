FROM python:3.12-slim
RUN pip install --no-cache-dir confluent-kafka==2.6.1 langchain==1.5.2 langchain-ollama==1.2.0 \
    pandas==2.2.3 pyarrow==18.1.0
RUN pip install --no-cache-dir --default-timeout=100 --retries 10 streamlit==1.40.2 plotly==5.24.1