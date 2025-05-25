FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    cmake \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    protobuf-compiler \
    libprotobuf-dev \
    python3-dev \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first (for better caching)
COPY requirements.txt .

# Upgrade pip and install wheel + compatible setuptools
RUN pip install --upgrade pip
RUN pip install --no-cache-dir wheel setuptools==59.5.0

# Install problematic dependencies individually
RUN pip install --no-cache-dir filterpy

# Replace CUDA-dependent torch with CPU version

# Install other dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY face_recognition_falsk.py .

# Create faces_db directory
RUN mkdir -p faces_db

# Copy the face detection model
COPY face_detection_best_weight.pt .

# Expose port
EXPOSE 5000

# Command to run the application
CMD ["python", "face_recognition_falsk.py"]