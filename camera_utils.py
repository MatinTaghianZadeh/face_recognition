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
    Optimized face capture function with guided head movements
    
    Args:
        person_name: Name of the person for folder creation
        faces_db: Database folder path
        camera: True for camera capture, False for video file
        capture_duration: Duration in seconds for camera capture (fixed at 20 seconds)
        frame_skip: Skip frames to avoid too many similar images
        min_face_size: Minimum face size for quality control
    """
    
    # Force capture duration to be 20 seconds for the guided sequence
    capture_duration = 20
    
    person_path = pathlib.Path(faces_db) / person_name
    person_path.mkdir(exist_ok=True, parents=True)
    
    # Initialize face detector for quality control
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    if not camera:
        # Video file processing (unchanged)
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
        # Camera capture with guided movements
        camera_value = int(input("Please enter 1 for external camera and 0 for webcam: "))
        video = cv2.VideoCapture(camera_value)
        
        if not video.isOpened():
            print("Couldn't open camera")
            return
        
        # Set camera properties for better quality
        video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        video.set(cv2.CAP_PROP_FPS, 30)
        
        print(f"Camera opened. Starting guided 20-second face capture sequence...")
        print("Follow the on-screen instructions for best results!")
        
        # Wait for user to be ready
        input("Press Enter when you're ready to start the 20-second sequence...")
        
        start_time = time.time()
        count = 1
        frame_count = 0
        saved_frames = 0
        last_save_time = 0
        
        # Define the instruction sequence
        def get_instruction_and_color(elapsed_time):
            if elapsed_time < 4:
                return "TURN YOUR HEAD RIGHT", (0, 255, 255)  # Yellow
            elif elapsed_time < 8:
                return "TURN YOUR HEAD LEFT", (0, 255, 255)   # Yellow
            elif elapsed_time < 12:
                return "BRING YOUR CHIN UP", (255, 0, 255)    # Magenta
            elif elapsed_time < 16:
                return "BRING YOUR CHIN DOWN", (255, 0, 255)  # Magenta
            elif elapsed_time < 20:
                return "LOOK STRAIGHT TO CAMERA", (0, 255, 0) # Green
            else:
                return "COMPLETE!", (0, 255, 0)               # Green
        
        while True:
            ret, frame = video.read()
            if not ret:
                print("Failed to capture frame")
                break
            
            frame_count += 1
            current_time = time.time()
            elapsed_time = current_time - start_time
            
            # Create display frame
            display_frame = frame.copy()
            frame_height, frame_width = display_frame.shape[:2]
            
            # Detect faces and draw rectangles
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            for (x, y, w, h) in faces:
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Get current instruction and color
            instruction, color = get_instruction_and_color(elapsed_time)
            
            # Add instruction text (large and centered)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.2
            thickness = 3
            
            # Get text size to center it
            text_size = cv2.getTextSize(instruction, font, font_scale, thickness)[0]
            text_x = (frame_width - text_size[0]) // 2
            text_y = 60
            
            # Add background rectangle for better visibility
            cv2.rectangle(display_frame, 
                         (text_x - 10, text_y - 35), 
                         (text_x + text_size[0] + 10, text_y + 10), 
                         (0, 0, 0), -1)
            
            # Add instruction text
            cv2.putText(display_frame, instruction, (text_x, text_y), 
                       font, font_scale, color, thickness)
            
            # Add timer and progress info
            remaining_time = max(0, capture_duration - elapsed_time)
            timer_text = f"Time remaining: {remaining_time:.1f}s"
            cv2.putText(display_frame, timer_text, (10, frame_height - 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            progress_text = f"Frames saved: {saved_frames}"
            cv2.putText(display_frame, progress_text, (10, frame_height - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Add progress bar
            progress = min(elapsed_time / capture_duration, 1.0)
            bar_width = frame_width - 40
            bar_height = 10
            bar_x = 20
            bar_y = frame_height - 100
            
            # Background bar
            cv2.rectangle(display_frame, (bar_x, bar_y), 
                         (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
            
            # Progress bar
            progress_width = int(bar_width * progress)
            cv2.rectangle(display_frame, (bar_x, bar_y), 
                         (bar_x + progress_width, bar_y + bar_height), (0, 255, 0), -1)
            
            cv2.imshow('Guided Face Capture', display_frame)
            
            # Auto-save frames with faces (more frequently during guided sequence)
            if (len(faces) > 0 and 
                frame_count % (frame_skip // 2) == 0 and  # Save more frequently
                current_time - last_save_time > 0.5):  # Every 0.5 seconds
                
                # Check face quality
                for (x, y, w, h) in faces:
                    if w >= min_face_size[0] and h >= min_face_size[1]:
                        # Add pose information to filename based on current instruction
                        pose_prefix = ""
                        if elapsed_time < 4:
                            pose_prefix = "right_"
                        elif elapsed_time < 8:
                            pose_prefix = "left_"
                        elif elapsed_time < 12:
                            pose_prefix = "up_"
                        elif elapsed_time < 16:
                            pose_prefix = "down_"
                        else:
                            pose_prefix = "straight_"
                        
                        frame_name = person_path / f"{pose_prefix}frame{count:04d}.jpg"
                        cv2.imwrite(str(frame_name), frame)
                        saved_frames += 1
                        count += 1
                        last_save_time = current_time
                        break
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Capture interrupted by user")
                break
            
            # Check time limit
            if elapsed_time >= capture_duration:
                print("20-second guided sequence complete!")
                break
        
        video.release()
        cv2.destroyAllWindows()
        
        print(f"Guided capture complete! Saved {saved_frames} frames from different poses.")
        print("Files saved with pose prefixes: right_, left_, up_, down_, straight_")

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