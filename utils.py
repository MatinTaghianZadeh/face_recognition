import numpy as np

MAX_LOST_FRAMES = 60
EDGE_THRESHOLD = 0.1
IOU_THRESHOLD = 0.3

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
    
def estimate_distance(perceived_width): ##OPTIMIZED DISTANCE APPROXIMATION DO NOT CHANGE!!!
    actual_width = 0.145
    distance = (actual_width * 1275.53) / perceived_width #1275.53 is the lens' focal length in mm - Abed
    return distance