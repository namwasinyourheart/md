FROM python:3.11-slim

RUN apt-get update && apt-get install -y \
    libreoffice \
    # libreoffice-writer \
    # fonts-dejavu \
    # fonts-liberation \
    # fonts-freefont-ttf \
    # ttf-mscorefonts-installer \
    # fontconfig \
    locales \
    && rm -rf /var/lib/apt/lists/*

# Locale cho tiếng Việt
RUN locale-gen en_US.UTF-8
ENV LANG=en_US.UTF-8

WORKDIR /app

# Chỉ copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# COPY app.py .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]