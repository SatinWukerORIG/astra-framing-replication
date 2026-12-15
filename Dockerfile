FROM python:3.11-slim
COPY requirements.txt /tmp/sfe-requirements.txt
RUN pip install --no-cache-dir -r /tmp/sfe-requirements.txt
