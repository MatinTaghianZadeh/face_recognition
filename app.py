import cv2
import numpy as np
if not hasattr(np, 'float'):
    np.float = float
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'bool'):
    np.bool = bool

from ultralytics import YOLO
import torch
from ByteTrack.yolox.tracker.byte_tracker import BYTETracker
from dataclasses import dataclass
from facenet_pytorch import InceptionResnetV1
import os
from sklearn.metrics.pairwise import cosine_similarity
import pathlib
from flask import Flask, request, jsonify, send_file
from datetime import datetime
import base64
import io
from PIL import Image
import json
from utils import *
from camera_utils import *
from config import *
# Initialize the Flask app
app = Flask(__name__)

# Load the face detection model
model = YOLO(MODEL_PATH)

tracker_args = TrackerArgs()
tracker = BYTETracker(tracker_args)

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"
face_recognizer = InceptionResnetV1(pretrained="vggface2").eval().to(device)

COLORS = np.random.randint(0, 255, size=(100, 3), dtype="uint8")

def get_face_embedding(face_img):
    """Convert face image to 128-D embedding."""
    face_img = cv2.resize(face_img, (160, 160))  # FaceNet input size
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = (face_img / 255.0).astype(np.float32)
    face_tensor = torch.tensor(face_img).permute(2, 0, 1).unsqueeze(0).float()
    embedding = face_recognizer(face_tensor.to(device))
    return embedding.detach().cpu().numpy().flatten()

face_db = {}  

def build_face_db(db_path="faces_db"):
    """Precompute embeddings for known faces."""
    global face_db
    face_db = {}
    
    if not os.path.exists(db_path):
        os.makedirs(db_path)
        return
    
    for person_name in os.listdir(db_path):
        person_dir = os.path.join(db_path, person_name)
        if not os.path.isdir(person_dir):
            continue
        embeddings = []
        for img_name in os.listdir(person_dir):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img_path = os.path.join(person_dir, img_name)
            try:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                embedding = get_face_embedding(img)
                embeddings.append(embedding)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        if embeddings:
            face_db[person_name] = embeddings

# Build face database on startup
build_face_db()

def recognize_face(face_img, threshold=0.7):
    """Match a face to the database."""
    query_embedding = get_face_embedding(face_img)
    best_match = "Unknown"
    best_score = 0
    for name, ref_embeddings in face_db.items():
        for ref_embedding in ref_embeddings:
            score = cosine_similarity([query_embedding], [ref_embedding])[0][0]
            if score > best_score and score > threshold:
                best_score = score
                best_match = name
    return best_match

def dynamic_confidence_threshold(box, width, height):
    """Dynamically adjust confidence threshold based on bounding box size."""
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    confidence = float(box.conf[0])
    
    # Calculate the bounding box area and adjust the threshold if necessary
    box_area = (x2 - x1) * (y2 - y1)
    frame_area = width * height
    size_ratio = box_area / frame_area
    
    # If the object occupies more than 50% of the frame, consider it too close
    if size_ratio > 0.5:
        return False  # Ignore very large objects (too close or leaving the frame)
    elif size_ratio > 0.3:
        confidence_threshold = 0.25  # Slightly lower threshold for medium-sized objects
    else:
        confidence_threshold = 0.3  # Default threshold for smaller objects

    return confidence >= confidence_threshold

def process_frame(frame):
    """
    Perform object detection and tracking on a single frame.
    """
    height, width, _ = frame.shape
    with torch.no_grad():
        results = model(frame)[0]

    dets = []
    class_ids = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        confidence = float(box.conf[0])
        class_id = int(box.cls[0])

        # Skip low-confidence detections
        if not dynamic_confidence_threshold(box, width, height):
            continue

        # Skip detections that are not in the central region
        if not is_object_in_central_region((x1, y1, x2, y2), width, height):
            continue

        dets.append([x1, y1, x2, y2, confidence])
        class_ids.append(class_id)

    if not dets:
        return []

    # Update the tracker
    dets_tensor = torch.tensor(dets, dtype=torch.float16)
    tracked_objects = tracker.update(dets_tensor, [height, width], [height, width])

    # Match detections to tracks and assign correct class IDs
    track_id_to_class = match_detections_to_tracks(dets, tracked_objects, class_ids, width, height)

    # Handle lost objects
    for track in tracked_objects:
        if track_id_to_class.get(track.track_id, -1) == -1:  # Lost object
            track.class_id = -1  # Mark as lost
        else:
            track.class_id = track_id_to_class.get(track.track_id, -1)

    return tracked_objects

def draw_tracked_objects(frame, tracked_objects):
    """Draw boxes and labels for tracked faces."""
    frame_height, frame_width = frame.shape[:2]
    output_results = []
    
    for track in tracked_objects:
        x1, y1, w, h = map(int, track.tlwh)
        x2, y2 = x1 + w, y1 + h
        track_id = track.track_id

        # Calculate center of bounding box
        center_x = (x1 + x2) // 2
        
        # Determine position (Left/Right/Center)
        if center_x < frame_width//2 - 50:  # 50 pixel buffer for center
            position = "Right"
        elif center_x > frame_width//2 + 50:
            position = "Left"
        else:
            position = "Center"

        # Extract face ROI and recognize
        face_img = frame[y1:y2, x1:x2]
        if face_img.size > 0 and min(face_img.shape[:2]) > 10:  # Check if ROI is valid and large enough
            name = recognize_face(face_img)
        else:
            name = "Unknown"
        
        distance = estimate_distance(w)
        distance_text = f"{distance:.2f}m" if distance else "N/A"
        
        result_dict = {
            "track_id": track_id,
            "name": name,
            "position": position,
            "distance": distance_text,
            "bbox": [x1, y1, x2, y2]
        }
        output_results.append(result_dict)
        
        color = [int(c) for c in COLORS[track_id % len(COLORS)]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Display name, ID and position
        display_text = f"{name} - {position} - {distance_text}"
        cv2.putText(frame, display_text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return frame, output_results

# Flask Routes

@app.route('/', methods=['GET'])
def home():
    """API information endpoint."""
    return jsonify({
        "message": "Face Tracking API",
        "endpoints": {
            "/process_frame": "POST - Process single image frame",
            "/process_video": "POST - Process video file", 
            "/add_face": "POST - Add new face to database",
            "/record_new_face": "POST - Record new face from camera/video",
            "/list_faces": "GET - List known faces",
            "/delete_face": "DELETE - Delete face from database",
            "/rebuild_db": "POST - Rebuild face database"
        },
        "face_count": len(face_db)
    })

@app.route('/process_frame', methods=['POST'])
def process_frame_api():
    """API endpoint to process a single image frame."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    file_bytes = file.read()

    if not file_bytes:
        return jsonify({'error': 'Uploaded image is empty'}), 400

    np_img = np.frombuffer(file_bytes, np.uint8)
    frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({'error': 'Invalid image format'}), 400

    return_image = request.form.get('return_image', 'false').lower() == 'true'

    tracked_objects = process_frame(frame)
    processed_frame, formatted_results = draw_tracked_objects(frame, tracked_objects)

    response_data = {
        'detections': formatted_results,
        'detection_count': len(formatted_results)
    }

    if return_image:
        _, buffer = cv2.imencode('.jpg', processed_frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        response_data['processed_image'] = img_base64

    return jsonify(response_data)

@app.route('/process_video', methods=['POST'])
def process_video_api():
    """API endpoint to process a video file."""
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    temp_video_path = "temp_input_video.mp4"
    
    try:
        file.save(temp_video_path)
        cap = cv2.VideoCapture(temp_video_path)
        
        if not cap.isOpened():
            return jsonify({'error': 'Could not open video file'}), 500
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Process every nth frame to speed up processing
        skip_frames = max(1, fps // 5)  # Process 5 frames per second
        
        all_detections = []
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % skip_frames == 0:
                tracked_objects = process_frame(frame)
                _, formatted_results = draw_tracked_objects(frame, tracked_objects)
                
                if formatted_results:
                    all_detections.append({
                        'frame': frame_idx,
                        'timestamp': frame_idx / fps,
                        'detections': formatted_results
                    })
            
            frame_idx += 1
            if frame_idx > 1000:  # Limit processing to avoid timeout
                break
        
        cap.release()
        os.remove(temp_video_path)
        
        return jsonify({
            'total_frames': frame_count,
            'processed_frames': len(all_detections),
            'detections': all_detections
        })
        
    except Exception as e:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
        return jsonify({'error': f'Error processing video: {str(e)}'}), 500

@app.route('/add_face', methods=['POST'])
def add_face_api():
    """API endpoint to add a new face to the database."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    if 'name' not in request.form:
        return jsonify({'error': 'No name provided'}), 400
    
    person_name = request.form['name'].strip()
    if not person_name:
        return jsonify({'error': 'Invalid name provided'}), 400
    
    file = request.files['image']
    file_bytes = file.read()
    
    if not file_bytes:
        return jsonify({'error': 'Uploaded image is empty'}), 400
    
    np_img = np.frombuffer(file_bytes, np.uint8)
    face_img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
    
    if face_img is None:
        return jsonify({'error': 'Invalid image format'}), 400
    
    person_path = pathlib.Path("faces_db") / person_name
    person_path.mkdir(exist_ok=True, parents=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_path = person_path / f"{timestamp}.jpg"
    cv2.imwrite(str(image_path), face_img)
    
    try:
        embedding = get_face_embedding(face_img)
        if person_name in face_db:
            face_db[person_name].append(embedding)
        else:
            face_db[person_name] = [embedding]
        
        return jsonify({
            'success': f'Added face for {person_name}',
            'total_faces': len(face_db[person_name])
        }), 200
    except Exception as e:
        return jsonify({'error': f'Failed to process face: {str(e)}'}), 500

@app.route('/record_new_face', methods=['POST'])
def record_new_face_api():
    """API endpoint to record a new face from camera."""
    if 'name' not in request.form:
        return jsonify({'error': 'No name provided'}), 400
    
    person_name = request.form['name'].strip()
    camera_id = int(request.form.get('camera_id', '0'))
    use_camera = request.form.get('use_camera', 'true').lower() == 'true'
    
    try:
        if use_camera:
            success = new_video(person_name, camera=True)
        else:
            # For API usage, we can't prompt for video path, so we'll use camera by default
            # or accept a video file upload
            if 'video' in request.files:
                video_file = request.files['video']
                temp_video_path = f"temp_video_{person_name}.mp4"
                video_file.save(temp_video_path)
                
                # Temporarily modify new_video to use the uploaded file
                video = cv2.VideoCapture(temp_video_path)
                if not video.isOpened():
                    return jsonify({'error': 'Could not open video file'}), 500
                
                person_path = pathlib.Path("faces_db") / person_name
                person_path.mkdir(exist_ok=True, parents=True)
                
                count = 0
                frames_saved = []
                
                while True:
                    ret, frame = video.read()
                    if not ret:
                        break
                    
                    if count % 10 == 0:
                        frame_name = f"frame_{count}.jpg"
                        save_path = str(person_path / frame_name)
                        cv2.imwrite(filename=save_path, img=frame)
                        frames_saved.append(frame_name)
                    
                    count += 1
                    if count >= 100:
                        break
                
                video.release()
                os.remove(temp_video_path)
                
                build_face_db()
                success = True
            else:
                success = new_video(person_name, camera=True)
        
        if success:
            return jsonify({
                'success': f'Successfully recorded faces for {person_name}',
                'face_count': len(face_db.get(person_name, []))
            }), 200
        else:
            return jsonify({'error': 'Failed to record face'}), 500
        
    except Exception as e:
        return jsonify({'error': f'Error recording face: {str(e)}'}), 500

@app.route('/list_faces', methods=['GET'])
def list_faces_api():
    """List all known faces in the database."""
    face_info = {}
    for name, embeddings in face_db.items():
        face_info[name] = {
            'embedding_count': len(embeddings),
            'images': []
        }
        
        person_path = pathlib.Path("faces_db") / name
        if person_path.exists():
            face_info[name]['images'] = [f.name for f in person_path.glob("*.jpg")]
    
    return jsonify({
        'face_count': len(face_db),
        'faces': face_info
    })

@app.route('/delete_face/<name>', methods=['DELETE'])
def delete_face_api(name):
    """Delete a face from the database."""
    try:
        person_path = pathlib.Path("faces_db") / name
        if person_path.exists():
            import shutil
            shutil.rmtree(person_path)
        
        if name in face_db:
            del face_db[name]
        
        return jsonify({'success': f'Deleted face data for {name}'}), 200
    except Exception as e:
        return jsonify({'error': f'Error deleting face: {str(e)}'}), 500

@app.route('/rebuild_db', methods=['POST'])
def rebuild_db_api():
    """Rebuild the face database."""
    try:
        build_face_db()
        return jsonify({
            'success': 'Face database rebuilt',
            'face_count': len(face_db)
        }), 200
    except Exception as e:
        return jsonify({'error': f'Error rebuilding database: {str(e)}'}), 500

if __name__ == "__main__":
    os.makedirs("faces_db", exist_ok=True)
    print(f"Starting Face Tracking API server...")
    print(f"Face database contains {len(face_db)} people")
    app.run(debug=True, host="0.0.0.0", port=5000)