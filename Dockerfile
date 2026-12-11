FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/app \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/chatbot
COPY requirements.txt .
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' requirements.txt)" \
    && python -m pip install -r requirements.txt \
    && python -m pip check

USER app
COPY settings.toml app.py chat.py chunks.py collect.py corpus.py engine.py retrieval.py semantic.py ./
COPY .streamlit/config.toml .streamlit/config.toml
COPY data/guidance.json data/passages.jsonl data/semantic.npz data/sources.json ./data/
COPY model/adapter ./model/adapter
RUN python -c "from chat import LawChat; reply = LawChat().chain.invoke('민법 제4조의 성년 나이는?'); assert '19세' in reply['answer'] and reply['sources'][0]['article'] == '제4조', reply"
ENV HF_HUB_OFFLINE=1
EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=7860"]
