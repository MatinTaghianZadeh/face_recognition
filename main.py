import cv2
import numpy as np
from ultralytics import YOLO
import torch
from ByteTrack.yolox.tracker.byte_tracker import BYTETracker
from dataclasses import dataclass
from facenet_pytorch import InceptionResnetV1
import torch.nn as nn
import os
from sklearn.metrics.pairwise import cosine_similarity
import pathlib



@dataclass(frozen=True)
class TrackerArgs:
  track_thresh:float= 0.5
  track_buffer:int = 10
  match_thresh:float = 0.8
  aspect_ratio_thresh: float = 3.0
  min_box_area: float = 1.0
  mot20: bool = False 
model=YOLO("face_detection_best_weight.pt")
tacker_args = TrackerArgs()
tracker = BYTETracker(tacker_args)
COCO_CLASSES = model.names
device = "cuda" if torch.cuda.is_available() else "cpu"
face_recognizer = InceptionResnetV1(pretrained="vggface2").eval().to(device)


COLORS = np.random.randint(0, 255, size=(len(COCO_CLASSES), 3), dtype="uint8")
# Adjust confidence threshold dynamically based on bounding box size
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
        embeddings = []
        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            img = cv2.imread(img_path)
            embedding = get_face_embedding(img)
            embeddings.append(embedding)
        face_db[person_name] = embeddings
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


import numpy as np

MAX_LOST_FRAMES = 60  # Max frames to consider an object lost
EDGE_THRESHOLD = 0.1  # Percentage of the object's bounding box on the edge of the screen
IOU_THRESHOLD = 0.3  # Minimum IoU threshold for matching

def compute_iou(boxes1, boxes2):
    """Compute the IoU (Intersection over Union) between two sets of bounding boxes."""
    iou = np.zeros((len(boxes1), len(boxes2)))

    for i, box1 in enumerate(boxes1):
        x1, y1, x2, y2 = box1
        area1 = (x2 - x1) * (y2 - y1)

        for j, box2 in enumerate(boxes2):
            x3, y3, x4, y4 = box2
            area2 = (x4 - x3) * (y4 - y3)

            inter_x1 = max(x1, x3)
            inter_y1 = max(y1, y3)
            inter_x2 = min(x2, x4)
            inter_y2 = min(y2, y4)

            inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            union_area = area1 + area2 - inter_area

            iou[i, j] = inter_area / union_area if union_area > 0 else 0

    return iou

def compute_center_of_bbox(bbox):
    """
    Computes the center of the bounding box (x1, y1, x2, y2)
    """
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, (y1 + y2) / 2  # Return center (cx, cy)

def match_detections_to_tracks(detections, tracks, class_ids, width, height):
    """
    Matches detected objects to tracked objects using IoU and center-based distance.
    Returns a dictionary mapping track_id -> class_id.
    """
    track_id_to_class = {}
    track_id_to_lost_frames = {}  # Dictionary to track how many frames an object has been lost

    if len(detections) == 0 or len(tracks) == 0:
        return track_id_to_class

    dets_array = np.array([det[:4] for det in detections])  # (x1, y1, x2, y2)
    tracks_array = np.array([track.tlwh for track in tracks])  # (x, y, w, h)

    # Convert from (x, y, w, h) to (x1, y1, x2, y2)
    tracks_array[:, 2:] += tracks_array[:, :2]

    # Compute IoU matrix
    iou_matrix = compute_iou(dets_array, tracks_array)

    # Calculate the centers of the detections and tracks
    dets_centers = [compute_center_of_bbox(det[:4]) for det in detections]
    tracks_centers = [compute_center_of_bbox(track.tlwh) for track in tracks]

    for track_idx, track in enumerate(tracks):
        best_match_idx = np.argmax(iou_matrix[:, track_idx])  # Best IoU match

        # If IoU is above the threshold and the center distance is not too large, match it
        if iou_matrix[best_match_idx, track_idx] > IOU_THRESHOLD:
            det_center = dets_centers[best_match_idx]
            track_center = tracks_centers[track_idx]

            # Calculate distance between track and detection centers
            distance = np.linalg.norm(np.array(track_center) - np.array(det_center))

            # Adjust confidence threshold based on distance
            adjusted_confidence = detections[best_match_idx][4]
            if distance > width * 0.5:  # If the object is far
                adjusted_confidence *= 1.5  # Allow a higher threshold for distant objects

            # For large objects, apply a more lenient classification
            bbox_width = detections[best_match_idx][2] - detections[best_match_idx][0]
            bbox_height = detections[best_match_idx][3] - detections[best_match_idx][1]
            bbox_area = bbox_width * bbox_height

            if bbox_area > 0.5 * width * height:  # Large object detected
                adjusted_confidence *= 0.8  # Lower confidence threshold for large objects

            # For objects that are too close and have small bounding boxes, apply fixed label if class history is available
            if adjusted_confidence > 0.3:  # Confidence threshold
                if track.track_id in track_id_to_class:
                    track_id_to_class[track.track_id] = track_id_to_class[track.track_id]  # Keep previous label
                else:
                    track_id_to_class[track.track_id] = class_ids[best_match_idx]
            else:
                track_id_to_class[track.track_id] = -1  # Low confidence, mark as unknown

            track_id_to_lost_frames[track.track_id] = 0  # Reset lost frame counter
        else:
            # If the object is mostly off-screen, mark as lost temporarily
            x1, y1, x2, y2 = track.tlwh
            if is_object_off_screen(x1, y1, x2, y2, width, height):
                track_id_to_class[track.track_id] = -1
                track_id_to_lost_frames[track.track_id] = track_id_to_lost_frames.get(track.track_id, 0) + 1

    # Handle lost objects: reset track if it's been lost for too many frames
    for track_id, lost_frames in track_id_to_lost_frames.items():
        if lost_frames > MAX_LOST_FRAMES:
            track_id_to_class[track_id] = -1  # Permanently lost

    return track_id_to_class






def is_object_off_screen(x1, y1, x2, y2, width, height, buffer_ratio=0.1):
    """
    Check if the object is mostly off-screen (i.e., outside the frame bounds with a buffer).
    """
    buffer_x = width * buffer_ratio
    buffer_y = height * buffer_ratio

    # Object is considered off-screen if it is mostly outside the frame
    return (
        x2 < buffer_x or  # Object is mostly to the left of the frame
        x1 > width - buffer_x or  # Object is mostly to the right of the frame
        y2 < buffer_y or  # Object is mostly above the frame
        y1 > height - buffer_y  # Object is mostly below the frame
    )


def is_object_in_central_region(bbox, width, height, central_ratio=0.7):
    """
    Check if the object's center is within the central region of the frame.
    """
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

def get_screen_position(bbox, frame_width):
    """
    Determine if object is on left or right side of screen
    Returns: "Left", "Right", or "Center"
    """
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2
    screen_center = frame_width / 2
    
    if center_x < screen_center - 0.1 * frame_width:  # 10% buffer for center
        return "Left"
    elif center_x > screen_center + 0.1 * frame_width:
        return "Right"
    else:
        return "Center"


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
            position = "Left"
        elif center_x > frame_width//2 + 50:
            position = "Right"
        else:
            position = "Center"

        # Extract face ROI and recognize
        face_img = frame[y1:y2, x1:x2]
        if face_img.size > 0 and min(face_img.shape[:2]) > 10:  # Check if ROI is valid and large enough
            name = recognize_face(face_img)
        else:
            name = "Unknown"

        color = [int(c) for c in COLORS[track_id % len(COLORS)]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Display name, ID and position
        display_text = f"{name} - {position}"
        cv2.putText(frame, display_text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return frame
from datetime import datetime
def new_video(person_name:str,
              faces_db="faces_db",
              camera:bool=False):
    if not camera:
        video_name = input("Please enter the name of the video")
        video_path = pathlib.Path("video/")
        video_file = video_path / video_name
        person_path = pathlib.Path(faces_db) / person_name
        person_path.mkdir(exist_ok=True, parents=True)
        
        video = cv2.VideoCapture(str(video_file))
        if not video.isOpened():
            print("Couldnt open the video")
            exit()
        count = 1
        while True:
            ret, frame = video.read()
            if not ret:
                break
            frame_name = person_path / f"frame{count}.jpg"
            cv2.imwrite(filename=frame_name, img=frame)

            count += 1

        video.release()

    else:

        camera_value = int(input("please enter 1 for external camera and 0 for webcam:"))
        video = cv2.VideoCapture(camera_value)
        count = 1
        second_now = datetime.now()
        person_path = pathlib.Path(faces_db) / person_name
        person_path.mkdir(exist_ok=True, parents=True)
        while True:
            ret, frame = video.read()
            if not ret:
                break
            frame = cv2.resize(frame, (224, 224))
            frame_name = person_path / f"frame{count}.jpg"
            cv2.imwrite(filename=frame_name, img=frame)
            count += 1

            second_current = (datetime.now() - second_now).seconds

            if second_current >= 20:
                break

        video.release()
        cv2.destroyAllWindows()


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

