# 1. Base image từ NVIDIA Triton server
FROM nvcr.io/nvidia/tritonserver:25.06-py3

# Install Python and pip
RUN apt-get update && \
    apt-get install -y python3 python3-pip python3-venv && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Set environment variables
ENV HF_HOME=/mnt/models-vol/cache_huggingface
ENV HF_XET_HIGH_PERFORMANCE=1

RUN ln -s /usr/bin/python3 /usr/bin/python

# 4. Cài các package Python cần thiết
RUN pip install torch transformers

# 5. (Optional) set working directory
# WORKDIR /workspace

# 6. (Optional) entrypoint nếu muốn chạy Triton server
# CMD ["tritonserver", "--model-repository=/models"]