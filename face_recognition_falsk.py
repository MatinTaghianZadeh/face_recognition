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
from flask import Flask, request, jsonify
from datetime import datetime

# Initialize the Flask app
app = Flask(__name__)

# Load the face detection model
model = YOLO("face_detection_best_weight.pt")
COCO_CLASSES = model.names

@dataclass(frozen=True)
class TrackerArgs:
    track_thresh: float = 0.5
    track_buffer: int = 10
    match_thresh: float = 0.8
    aspect_ratio_thresh: float = 3.0
    min_box_area: float = 1.0
    mot20: bool = False

tracker_args = TrackerArgs()
tracker = BYTETracker(tracker_args)

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"
face_recognizer = InceptionResnetV1(pretrained="vggface2").eval().to(device)

COLORS = np.random.randint(0, 255, size=(len(COCO_CLASSES), 3), dtype="uint8")

# Constants
MAX_LOST_FRAMES = 60
IOU_THRESHOLD = 0.3
EDGE_THRESHOLD = 0.1

# Face recognition functions
def get_face_embedding(face_img):
    """Convert face image to 128-D embedding."""
    face_img = cv2.resize(face_img, (160, 160))  # FaceNet input size
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = (face_img / 255.0).astype(np.float32)
    face_tensor = torch.tensor(face_img).permute(2, 0, 1).unsqueeze(0).float()
    embedding = face_recognizer(face_tensor.to(device))
    return embedding.detach().cpu().numpy().flatten()

face_db = {}  # Format: {"name": [embedding1, embedding2, ...]}

def build_face_db(db_path="faces_db"):
    """Precompute embeddings for known faces."""
    for person_name in os.listdir(db_path):
        person_dir = os.path.join(db_path, person_name)
        if not os.path.isdir(person_dir):
            continue
        embeddings = []
        for img_name in os.listdir(person_dir):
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
try:
    build_face_db()
    print(f"Face database built with {len(face_db)} people")
except Exception as e:
    print(f"Error building face database: {e}")
    face_db = {}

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
    return best_match, best_score

def dynamic_confidence_threshold(box, width, height):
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

def is_object_in_central_region(bbox, width, height, central_ratio=0.7):
    """Check if the object's center is within the central region of the frame."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2  # Bounding box center

    # Define the central region boundaries
    central_width = width * central_ratio
    central_height = height * central_ratio
    left_bound = (width - central_width) / 2
    right_bound = width - left_bound
    top_bound = (height - central_height) / 2
    bottom_bound = height - top_bound

    # Check if the center is within the central region
    return left_bound <= cx <= right_bound and top_bound <= cy <= bottom_bound

def process_frame(frame, track_central_only=True):
    """Perform face detection and tracking on a single frame."""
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

        # Skip detections that are not in the central region if enabled
        if track_central_only and not is_object_in_central_region((x1, y1, x2, y2), width, height):
            continue

        dets.append([x1, y1, x2, y2, confidence])
        class_ids.append(class_id)

    if not dets:
        return []

    # Update the tracker
    dets_tensor = torch.tensor(dets, dtype=torch.float32)
    tracked_objects = tracker.update(dets_tensor, [height, width], [height, width])

    # Attach class_ids manually
    for i, track in enumerate(tracked_objects):
        if i < len(class_ids):
            track.class_id = class_ids[i]  # Dynamically add attribute

    return tracked_objects

def draw_tracked_objects(frame, tracked_objects):
    """Draw boxes and labels for tracked faces."""
    frame_height, frame_width = frame.shape[:2]
    output_results = []
    
    for track in tracked_objects:
        tlwh = track.tlwh
        track_id = track.track_id
        x1, y1, w, h = map(int, tlwh)
        x2, y2 = x1 + w, y1 + h
        
        # Calculate center of bounding box for position detection
        center_x = (x1 + x2) // 2
        
        # Determine position (Left/Right/Center)
        if center_x < frame_width//2 - 50:  # 50 pixel buffer for center
            position = "left"
        elif center_x > frame_width//2 + 50:
            position = "right"
        else:
            position = "center"

        # Extract face ROI and recognize
        face_img = frame[y1:y2, x1:x2]
        if face_img.size > 0 and min(face_img.shape[:2]) > 10:  # Check if ROI is valid and large enough
            name, confidence = recognize_face(face_img)
            confidence_text = f"{confidence:.2f}"
        else:
            name = "Unknown"
            confidence_text = "N/A"

        # Format output
        output_str = f"ID:{track_id}-Name:{name}-Position:{position}-Conf:{confidence_text}"
        output_results.append(output_str)
        
        # Draw bounding box and label
        color = [int(c) for c in COLORS[track_id % len(COLORS)]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, output_str, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return frame, output_results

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

    # Get parameter for whether to track only central region
    track_central_only = request.form.get('track_central_only', 'true').lower() == 'true'

    tracked_objects = process_frame(frame, track_central_only)
    frame, formatted_results = draw_tracked_objects(frame, tracked_objects)

    # Encode the processed image
    _, buffer = cv2.imencode('.jpg', frame)
    img_str = buffer.tobytes()

    return jsonify({
        'detections': formatted_results,
        'processed_image': img_str
    })

@app.route('/add_face', methods=['POST'])
def add_face_api():
    """API endpoint to add a new face to the database."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    if 'name' not in request.form:
        return jsonify({'error': 'No name provided'}), 400
    
    person_name = request.form['name']
    file = request.files['image']
    file_bytes = file.read()
    
    if not file_bytes:
        return jsonify({'error': 'Uploaded image is empty'}), 400
    
    np_img = np.frombuffer(file_bytes, np.uint8)
    face_img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
    
    if face_img is None:
        return jsonify({'error': 'Invalid image format'}), 400
    
    # Save the face image
    person_path = pathlib.Path("faces_db") / person_name
    person_path.mkdir(exist_ok=True, parents=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_path = person_path / f"{timestamp}.jpg"
    cv2.imwrite(str(image_path), face_img)
    
    # Update the face database with the new face
    try:
        embedding = get_face_embedding(face_img)
        if person_name in face_db:
            face_db[person_name].append(embedding)
        else:
            face_db[person_name] = [embedding]
        
        return jsonify({'success': f'Added face for {person_name}'}), 200
    except Exception as e:
        return jsonify({'error': f'Failed to process face: {str(e)}'}), 500

@app.route('/record_new_face', methods=['POST'])
def record_new_face_api():
    """API endpoint to record a new face from video or camera."""
    if 'name' not in request.form:
        return jsonify({'error': 'No name provided'}), 400
    
    person_name = request.form['name']
    use_camera = request.form.get('use_camera', 'false').lower() == 'true'
    
    if use_camera:
        camera_value = int(request.form.get('camera_id', '0'))
        try:
            video = cv2.VideoCapture(camera_value)
            if not video.isOpened():
                return jsonify({'error': 'Could not open camera'}), 500
                
            person_path = pathlib.Path("faces_db") / person_name
            person_path.mkdir(exist_ok=True, parents=True)
            
            count = 0
            second_now = datetime.now()
            frames_saved = []
            
            while True:
                ret, frame = video.read()
                if not ret:
                    break
                
                frame = cv2.resize(frame, (224, 224))
                frame_name = f"frame{count}.jpg"
                save_path = str(person_path / frame_name)
                cv2.imwrite(filename=save_path, img=frame)
                frames_saved.append(save_path)
                count += 1
                
                second_current = (datetime.now() - second_now).seconds
                if second_current >= 20 or count >= 30:  # 20 seconds or 30 frames max
                    break
            
            video.release()
            
            # Rebuild the face database
            build_face_db()
            
            return jsonify({
                'success': f'Recorded {count} frames for {person_name}',
                'frames': frames_saved
            }), 200
            
        except Exception as e:
            return jsonify({'error': f'Error recording from camera: {str(e)}'}), 500
    else:
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
            
        file = request.files['video']
        temp_video_path = "temp_video.mp4"
        
        try:
            file.save(temp_video_path)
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
                
                # Save every 10th frame to avoid redundancy
                if count % 10 == 0:
                    frame_name = f"frame{count}.jpg"
                    save_path = str(person_path / frame_name)
                    cv2.imwrite(filename=save_path, img=frame)
                    frames_saved.append(save_path)
                
                count += 1
                if count >= 300:  # Limit to 300 frames processed
                    break
            
            video.release()
            os.remove(temp_video_path)
            
            # Rebuild the face database
            build_face_db()
            
            return jsonify({
                'success': f'Processed video and saved {len(frames_saved)} frames for {person_name}',
                'frames': frames_saved
            }), 200
            
        except Exception as e:
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            return jsonify({'error': f'Error processing video: {str(e)}'}), 500

if __name__ == "__main__":
    # Make sure the faces_db directory exists
    os.makedirs("faces_db", exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5000)