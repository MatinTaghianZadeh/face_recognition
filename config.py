from dataclasses import dataclass
import pathlib

@dataclass(frozen=True)
class TrackerArgs:
    track_thresh: float = 0.5
    track_buffer: int = 10
    match_thresh: float = 0.8
    aspect_ratio_thresh: float = 3.0
    min_box_area: float = 1.0
    mot20: bool = False

# Path configurations
BASE_DIR = pathlib.Path(__file__).parent
FACES_DB = BASE_DIR / "faces_db"
VIDEO_DIR = BASE_DIR / "video"

# Model paths
MODEL_PATH = "face_detection_best_weight.pt"

# Recognition thresholds
FACE_RECOGNITION_THRESHOLD = 0.7
MIN_FACE_SIZE = (100, 100)  # (width, height)

# Camera settings
DEFAULT_CAPTURE_DURATION = 20  # seconds
FRAME_SKIP = 5