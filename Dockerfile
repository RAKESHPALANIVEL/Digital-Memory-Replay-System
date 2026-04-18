# ============================================================
# deployment/Dockerfile
# PURPOSE: Docker container definition for the platform.
# Builds a container with Python + all dependencies.
# ============================================================

FROM python:3.11-slim

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxext6 libxrender-dev \
    libgomp1 libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy and install Python requirements first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy entire project
COPY . .

# Create necessary directories
RUN mkdir -p logs models

# Expose ports
EXPOSE 8000 8501

# Default: run the pipeline demo
CMD ["python", "main.py"]
