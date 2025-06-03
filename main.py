import cv2
from ultralytics import YOLO
import torch
from ByteTrack.yolox.tracker.byte_tracker import BYTETracker
from facenet_pytorch import InceptionResnetV1
import os
from sklearn.metrics.pairwise import cosine_similarity
from utils import *
from config import *
from camera_utils import *

model=YOLO(MODEL_PATH)
tacker_args = TrackerArgs()
tracker = BYTETracker(tacker_args)
device = "cuda" if torch.cuda.is_available() else "cpu"
face_recognizer = InceptionResnetV1(pretrained="vggface2").eval().to(device)
COLORS = np.random.randint(0, 255, size=(1, 3), dtype="uint8")
# Adjust confidence threshold dynamically based on bounding box size
face_db = {}  # Format: {"name": [embedding1, embedding2, ...]}

def get_face_embedding(face_img):
    """Convert face image to 128-D embedding."""
    face_img = cv2.resize(face_img, (160, 160))  # FaceNet input size
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = (face_img / 255.0).astype(np.float32)
    face_tensor = torch.tensor(face_img).permute(2, 0, 1).unsqueeze(0).float()
    embedding = face_recognizer(face_tensor.to(device))
    return embedding.detach().cpu().numpy().flatten()

def build_face_db(db_path="faces_db"):
    """Precompute embeddings for known faces - only load people not already in database."""
    global face_db
    
    if not os.path.exists(db_path):
        print(f"Face database directory '{db_path}' not found. Creating empty database.")
        return
    
    print("Building face database...")
    total_faces = 0
    new_people_loaded = 0
    
    for person_name in os.listdir(db_path):
        person_dir = os.path.join(db_path, person_name)
        if not os.path.isdir(person_dir):
            continue
        
        # Skip if person is already in database
        if person_name in face_db:
            print(f"Skipping {person_name} - already loaded with {len(face_db[person_name])} embeddings")
            continue
            
        embeddings = []
        person_face_count = 0
        
        for img_name in os.listdir(person_dir):
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                continue
                
            img_path = os.path.join(person_dir, img_name)
            try:
                img = cv2.imread(img_path)
                if img is None:
                    print(f"Warning: Could not load image {img_path}")
                    continue
                    
                embedding = get_face_embedding(img)
                embeddings.append(embedding)
                person_face_count += 1
                total_faces += 1
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        
        if embeddings:
            face_db[person_name] = embeddings
            new_people_loaded += 1
            print(f"Loaded {person_face_count} faces for {person_name}")
    
    if new_people_loaded > 0:
        print(f"Added {new_people_loaded} new people with {total_faces} face encodings")
    else:
        print("No new people to load - database is up to date")
    print(f"Total people in database: {len(face_db)}")
    print(f"Total face encodings: {sum(len(embeddings) for embeddings in face_db.values())}")

def add_person_to_db(person_name, db_path="faces_db"):
    """Add a specific person's faces to the database without rebuilding everything"""
    global face_db
    
    person_dir = os.path.join(db_path, person_name)
    if not os.path.exists(person_dir):
        print(f"Warning: Directory for {person_name} not found at {person_dir}")
        return
    
    print(f"Adding faces for {person_name} to database...")
    embeddings = []
    
    for img_name in os.listdir(person_dir):
        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            continue
            
        img_path = os.path.join(person_dir, img_name)
        try:
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: Could not load image {img_path}")
                continue
                
            embedding = get_face_embedding(img)
            embeddings.append(embedding)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    if embeddings:
        # Always overwrite existing embeddings for this person to include latest images
        face_db[person_name] = embeddings
        print(f"Successfully added/updated {len(embeddings)} face encodings for {person_name}")
        print(f"Database now contains {len(face_db)} people with {sum(len(emb) for emb in face_db.values())} total encodings")
    else:
        print(f"No valid face images found for {person_name}")

def reload_face_encodings():
    """Reload the entire face database - use this if you want to rebuild everything"""
    print("Reloading entire face database...")
    build_face_db()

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
    frame_height, frame_width = frame.shape[:2]
    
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
        color = [int(c) for c in COLORS[track_id % len(COLORS)]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Display name, ID and position
        display_text = f"{name} - {position} - {distance_text}"
        cv2.putText(frame, display_text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return frame

def main():
    cap = cv2.VideoCapture(0)  

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        tracked_objects = process_frame(frame)
        frame = draw_tracked_objects(frame, tracked_objects)

        # Add position legend
        
        cv2.imshow("Face Tracking with Position Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    new = input("Do you want to add any new face? Please enter yes or no: ")
    if new.lower() == "yes":
        video = input("Do you want to take a video? ")
        name = input("What is the name of the person? ")
        
        if video.lower() == "yes":
            new_video(name, camera=True)
        else:
            new_video(name, camera=False)
        
        add_person_to_db(name)
        main()
    else:
        main()