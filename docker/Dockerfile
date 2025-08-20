# ==============================================================================
# Stage 1: Base Image and System Dependencies
# ==============================================================================
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=off \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_CACHE_DIR=/app/models_hf \
    HF_HOME=${MODEL_CACHE_DIR}

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3-pip git wget unzip \
    libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev \
    libjpeg-dev libpng-dev && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# Stage 2: Python Environment and Dependency Installation
# ==============================================================================
WORKDIR /app
RUN python3.10 -m pip install --upgrade pip

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN pip install --no-cache-dir \
    torch==2.1.2 torchvision==0.16.2 xformers==0.0.23.post1 \
    --index-url https://download.pytorch.org/whl/cu118

RUN pip install 'git+https://github.com/deepinsight/insightface.git#subdirectory=python-package'

# ==============================================================================
# Stage 3: COPY Pre-downloaded Models (ローカルからモデルをコピー)
# ==============================================================================

# 【重要】事前にローカルにダウンロードしたモデルファイルをコンテナにコピーします。
# これにより、ビルド中のネットワークダウンロードが不要になります。
# Dockerfileと同じ階層(F:\my_docker_project)に "models_hf" フォルダがあることを確認してください。
#COPY models_hf/ /app/models_hf/

# ==============================================================================
# Stage 4: Application Code and Execution
# ==============================================================================
COPY ./app /app/app
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
