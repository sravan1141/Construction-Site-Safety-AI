"""
Process a video file and save the output with detections.
"""

from ultralytics import YOLO
import cv2
import os
import numpy as np
from datetime import datetime
import json

# Class IDs from the model
CLASS_IDS = {
    'Hardhat': 0,
    'NO-Hardhat': 2,  # This is the class ID for people without hardhats
    'Person': 5
}

# Colors for visualization
COLORS = {
    'violation': (0, 0, 255),  # Red for violations
    'safe': (0, 255, 0),       # Green for safe
    'warning': (0, 255, 255)   # Yellow for warnings
}

def process_video(video_path, output_path=None):
    """
    Process a video file and save the output with detections.
    
    Args:
        video_path (str): Path to the input video file
        output_path (str, optional): Path to save the output video. If None, a default path will be used.
    """
    if output_path is None:
        # Create a default output path if none provided
        os.makedirs('output/videos', exist_ok=True)
        output_path = os.path.join('output', 'videos', f'detected_{os.path.basename(video_path)}')
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Call the detection function
    detect_ppe_video(video_path, output_path)
    return output_path

def detect_ppe_video(video_path, output_path='output/detection_video.mp4'):
    """
    Process a video file, detect safety violations, and save the output with alerts.
    
    Args:
        video_path (str): Path to the input video file
        output_path (str): Path to save the output video with violations marked
    """
    try:
        # Load the custom trained model
        model = YOLO('models/best.pt')
        
        # Open the video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\nProcessing video: {os.path.basename(video_path)}")
        print(f"Resolution: {frame_width}x{frame_height}, FPS: {fps}, Total frames: {total_frames}")
        print(f"Output will be saved to: {os.path.abspath(output_path)}")
        
        # Define the codec and create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        # Initialize violation tracking
        violations = []
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Make a copy of the frame for drawing
            annotated_frame = frame.copy()
            
            # Run YOLOv8 inference on the frame
            results = model(frame, verbose=False)  # Set verbose=False to reduce output
            
            # Get detections
            detections = results[0].boxes.data.cpu().numpy()
            
            # Separate detections into persons and hardhats
            persons = []
            hardhats = []
            no_hardhats = []
            
            for det in detections:
                x1, y1, x2, y2, conf, cls_id = det
                cls_id = int(cls_id)
                
                # Convert to integers for drawing
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                
                if cls_id == CLASS_IDS['Person']:
                    persons.append((x1, y1, x2, y2, conf))
                elif cls_id == CLASS_IDS['Hardhat']:
                    hardhats.append((x1, y1, x2, y2, conf))
                elif cls_id == CLASS_IDS['NO-Hardhat']:
                    no_hardhats.append((x1, y1, x2, y2, conf))
            
            # Track violations in this frame
            frame_violations = []
            
            # Check for persons without hardhats
            for person in persons:
                px1, py1, px2, py2, p_conf = person
                person_center = ((px1 + px2) // 2, (py1 + py2) // 2)
                
                # Check if person has a hardhat
                has_hardhat = False
                for hx1, hy1, hx2, hy2, h_conf in hardhats:
                    # If hardhat is inside person's bounding box
                    if (hx1 >= px1 and hx2 <= px2 and 
                        hy1 >= py1 and hy2 <= py2):
                        has_hardhat = True
                        # Draw green box around hardhat
                        cv2.rectangle(annotated_frame, (hx1, hy1), (hx2, hy2), COLORS['safe'], 2)
                        break
                
                # Check for NO-Hardhat detections
                if not has_hardhat:
                    for nhx1, nhy1, nhx2, nhy2, nh_conf in no_hardhats:
                        # If NO-Hardhat is inside person's bounding box
                        if (nhx1 >= px1 and nhx2 <= px2 and 
                            nhy1 >= py1 and nhy2 <= py2):
                            has_hardhat = False
                            break
                
                # If no hardhat found, mark as violation
                if not has_hardhat:
                    # Draw red box around person
                    cv2.rectangle(annotated_frame, (px1, py1), (px2, py2), COLORS['violation'], 2)
                    cv2.putText(annotated_frame, 'NO HELMET!', (px1, py1 - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['violation'], 2)
                    
                    # Add to violations
                    violation = {
                        'frame': frame_count,
                        'time_seconds': frame_count / fps,
                        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        'bbox': [int(px1), int(py1), int(px2), int(py2)],
                        'confidence': float(p_conf)
                    }
                    frame_violations.append(violation)
            
            # Add frame number and FPS to the frame
            cv2.putText(annotated_frame, f'Frame: {frame_count}/{total_frames}', (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Add violation count to the frame
            if frame_violations:
                violations.extend(frame_violations)
                cv2.putText(annotated_frame, f'VIOLATIONS: {len(frame_violations)}', 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['violation'], 2)
            
            # Write the frame to the output video
            out.write(annotated_frame)
            
            # Print progress
            frame_count += 1
            if frame_count % 30 == 0:  # Print every 30 frames
                print(f"Processed {frame_count}/{total_frames} frames ({frame_count/total_frames*100:.1f}%) - {len(violations)} total violations", end='\r')
        
        # Release everything
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        # Save violations to a JSON file
        violation_log_path = os.path.splitext(output_path)[0] + '_violations.json'
        with open(violation_log_path, 'w') as f:
            json.dump({
                'video_path': video_path,
                'total_frames': frame_count,
                'duration_seconds': frame_count / fps,
                'total_violations': len(violations),
                'violations': violations
            }, f, indent=2)
        
        print(f"\nVideo processing complete. Output saved to: {os.path.abspath(output_path)}")
        print(f"Violation log saved to: {os.path.abspath(violation_log_path)}")
        
        return output_path
        
    except Exception as e:
        print(f"\nError processing video {os.path.basename(video_path)}: {str(e)}")
        return None

if __name__ == "__main__":
    # Test the model on a sample video
    test_video = 'source_files/hardhat.mp4'
    if os.path.exists(test_video):
        print(f"Running detection on {test_video}")
        process_video(test_video)
    else:
        print(f"Test video not found at {test_video}")
        print("Please make sure the file exists.")
