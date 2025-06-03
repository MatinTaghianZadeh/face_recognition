import cv2
import time
import pathlib
from config import FACES_DB, VIDEO_DIR, MIN_FACE_SIZE, DEFAULT_CAPTURE_DURATION, FRAME_SKIP

def new_video(person_name: str,
              faces_db="faces_db",
              camera: bool = False,
              capture_duration: int = 20,
              frame_skip: int = 5,
              min_face_size: tuple = (100, 100)):
    """
    Optimized face capture function
    
    Args:
        person_name: Name of the person for folder creation
        faces_db: Database folder path
        camera: True for camera capture, False for video file
        capture_duration: Duration in seconds for camera capture
        frame_skip: Skip frames to avoid too many similar images
        min_face_size: Minimum face size for quality control
    """
    
    person_path = pathlib.Path(faces_db) / person_name
    person_path.mkdir(exist_ok=True, parents=True)
    
    # Initialize face detector for quality control
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    if not camera:
        # Video file processing
        video_name = input("Please enter the name of the video (with extension): ")
        video_path = pathlib.Path("video/")
        
        # Ensure video directory exists
        video_path.mkdir(exist_ok=True)
        
        video_file = video_path / video_name
        
        # Try common extensions if file not found
        if not video_file.exists():
            common_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv']
            found = False
            
            # If no extension provided, try adding common ones
            if '.' not in video_name:
                for ext in common_extensions:
                    test_file = video_path / (video_name + ext)
                    if test_file.exists():
                        video_file = test_file
                        found = True
                        print(f"Found video: {video_file}")
                        break
            
            if not found:
                print(f"Video file not found: {video_file}")
                print(f"Available files in {video_path}:")
                for file in video_path.iterdir():
                    if file.is_file():
                        print(f"  - {file.name}")
                return
            
        video = cv2.VideoCapture(str(video_file))
        if not video.isOpened():
            print("Couldn't open the video")
            return
            
        print("Processing video...")
        count = 1
        frame_count = 0
        saved_frames = 0
        
        while True:
            ret, frame = video.read()
            if not ret:
                break
                
            frame_count += 1
            
            # Skip frames to reduce redundancy
            if frame_count % frame_skip != 0:
                continue
            
            # Detect faces for quality control
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            # Only save frames with detectable faces
            if len(faces) > 0:
                # Check if face is large enough
                for (x, y, w, h) in faces:
                    if w >= min_face_size[0] and h >= min_face_size[1]:
                        frame_name = person_path / f"frame{count:04d}.jpg"
                        cv2.imwrite(str(frame_name), frame)
                        saved_frames += 1
                        count += 1
                        break
        
        video.release()
        print(f"Video processing complete. Saved {saved_frames} frames with faces.")
        
    else:
        # Camera capture
        camera_value = int(input("Please enter 1 for external camera and 0 for webcam: "))
        video = cv2.VideoCapture(camera_value)
        
        if not video.isOpened():
            print("Couldn't open camera")
            return
        
        # Set camera properties for better quality
        video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        video.set(cv2.CAP_PROP_FPS, 30)
        
        print(f"Camera opened. Recording for {capture_duration} seconds...")
        print("Press 'q' to quit early, 's' to save current frame manually")
        
        start_time = time.time()
        count = 1
        frame_count = 0
        saved_frames = 0
        last_save_time = 0
        
        while True:
            ret, frame = video.read()
            if not ret:
                print("Failed to capture frame")
                break
            
            frame_count += 1
            current_time = time.time()
            elapsed_time = current_time - start_time
            
            # Display the frame
            display_frame = frame.copy()
            
            # Detect faces and draw rectangles
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            for (x, y, w, h) in faces:
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(display_frame, f"Face: {w}x{h}", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            
            # Add info text
            info_text = f"Time: {elapsed_time:.1f}s | Saved: {saved_frames} | Press 'q' to quit, 's' to save"
            cv2.putText(display_frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow('Face Capture', display_frame)
            
            # Auto-save frames with faces (but not too frequently)
            if (len(faces) > 0 and 
                frame_count % frame_skip == 0 and 
                current_time - last_save_time > 1.0):  # At least 1 second between saves
                
                # Check face quality
                for (x, y, w, h) in faces:
                    if w >= min_face_size[0] and h >= min_face_size[1]:
                        frame_name = person_path / f"cam_frame{count:04d}.jpg"
                        cv2.imwrite(str(frame_name), frame)
                        saved_frames += 1
                        count += 1
                        last_save_time = current_time
                        print(f"Auto-saved frame {saved_frames} with face {w}x{h}")
                        break
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Manual save
                frame_name = person_path / f"manual_frame{count:04d}.jpg"
                cv2.imwrite(str(frame_name), frame)
                saved_frames += 1
                count += 1
                print(f"Manually saved frame {saved_frames}")
            
            # Check time limit
            if elapsed_time >= capture_duration:
                break
        
        video.release()
        cv2.destroyAllWindows()
        
        print(f"Camera capture complete. Saved {saved_frames} frames in {elapsed_time:.1f} seconds.")

# Additional utility function for batch processing
def process_existing_images(person_name: str, 
                          source_folder: str,
                          faces_db="faces_db",
                          min_face_size: tuple = (100, 100)):
    """
    Process existing images and filter for face quality
    """
    source_path = pathlib.Path(source_folder)
    person_path = pathlib.Path(faces_db) / person_name
    person_path.mkdir(exist_ok=True, parents=True)
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    processed = 0
    saved = 0
    
    for img_file in source_path.glob("*.jpg"):
        img = cv2.imread(str(img_file))
        if img is None:
            continue
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        processed += 1
        
        # Save only images with good quality faces
        for (x, y, w, h) in faces:
            if w >= min_face_size[0] and h >= min_face_size[1]:
                new_name = person_path / f"processed_{saved:04d}_{img_file.name}"
                cv2.imwrite(str(new_name), img)
                saved += 1
                break
    
    print(f"Processed {processed} images, saved {saved} with good faces.")