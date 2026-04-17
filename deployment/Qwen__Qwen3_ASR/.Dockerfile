# Base image
FROM qwenllm/qwen3-asr:latest

# Set working directory
WORKDIR /data/shared/Qwen3-ASR

# (Optional) Copy local files vào container nếu cần
# COPY . /data/shared/Qwen3-ASR

# Expose port trong container
EXPOSE 80

# Default command (có thể chỉnh tùy app bên trong image)
CMD ["/bin/bash"]