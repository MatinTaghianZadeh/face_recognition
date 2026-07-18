# Face Recognition Pipeline

A real-time face recognition system combining YOLOv8 for face detection and FaceNet (InceptionResnetV1) for face embedding/recognition, achieving 99.2% accuracy.

## Overview

This project implements an end-to-end face detection and recognition pipeline designed for real-time performance. It uses YOLOv8 to detect faces in video/image streams, then generates facial embeddings via a fine-tuned InceptionResnetV1 (FaceNet) model to identify and match faces against a known set of identities. Multi-object tracking is handled via ByteTrack to maintain consistent identity across video frames.

## Features

- Face detection using a custom-trained YOLOv8 weight (face_detection_best_weight.pt)
- Face recognition/embedding via facenet_pytorch (InceptionResnetV1)
- Multi-face tracking across video frames using ByteTrack
- Camera integration for real-time inference (camera_utils.py)
- Dockerized deployment for easy setup and reproducibility
- 99.2% recognition accuracy on evaluation set

## Tech Stack

- Python 3.x
- PyTorch
- YOLOv8 (Ultralytics)
- facenet-pytorch (InceptionResnetV1)
- ByteTrack (multi-object tracking)
- OpenCV
- Docker / Docker Compose

## Project Structure

- ByteTrack/ — Multi-object tracking module
- facenet_pytorch/ — FaceNet embedding model
- app.py — Main application entry point
- camera_utils.py — Camera capture and stream handling
- config.py — Configuration settings
- face_detection_best_weight.pt — Trained YOLOv8 face detection weights
- main.py — Core pipeline logic
- utils.py — Helper functions
- Dockerfile — Container build definition
- docker-compose.yml — Multi-container orchestration
- requirements.txt — Python dependencies

## Setup

### Local

git clone https://github.com/MatinTaghianZadeh/face_recognition.git
cd face_recognition
pip install -r requirements.txt
python main.py

### Docker

docker-compose up --build

## How It Works

1. Detection — Each frame is passed through the YOLOv8 model to locate face bounding boxes.
2. Tracking — ByteTrack assigns consistent IDs to detected faces across frames.
3. Embedding — Detected face crops are passed through InceptionResnetV1 to generate a facial embedding vector.
4. Matching — Embeddings are compared against a database of known identities using similarity scoring to determine a match.

## Results

- 99.2% face recognition accuracy on the evaluation dataset
- Real-time performance suitable for edge/embedded deployment

## Author

Matin Taghianzadeh — AI Engineer specializing in computer vision, LLMs, and edge AI.
GitHub: https://github.com/MatinTaghianZadeh
