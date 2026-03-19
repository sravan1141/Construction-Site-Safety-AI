import os
import cv2
import json
import numpy as np
from datetime import datetime
from collections import defaultdict
from ultralytics import YOLO

# Configuration
CONFIG = {
    'model_path': 'models/best.pt',
    'confidence_threshold': 0.10,    # Lowered threshold for better person detection
    'iou_threshold': 0.25,          # Lower IoU to handle overlapping detections
    'img_size': 1280,               # Keep larger size for better small object detection
    'agnostic_nms': False,          # Use class-specific NMS to better distinguish between classes
    'max_det': 500,                 # Increase maximum detections
    'output_dir': 'output/images',
    'class_names': {
        0: "Hardhat",
        1: "Mask",
        2: "NO-Hardhat",
        3: "NO-Mask",
        4: "NO-Safety Vest",
        5: "Person",
        6: "Safety Cone",
        7: "Safety Vest",
        8: "machinery",
        9: "vehicle"
    },
    'colors': {
        'violation': (0, 0, 255),    # Red
        'safe': (0, 255, 0),         # Green
        'text': (255, 255, 255),     # White
        'person': (255, 255, 0),     # Yellow for person
        'equipment': (255, 0, 255)   # Magenta for equipment
    },
    # Class-specific settings
    'class_settings': {
        'Person': {
            'min_confidence': 0.08,  # Even lower threshold for person detection
            'min_size': 0.001,       # Minimum size as fraction of image area
            'color': (255, 255, 0)   # Yellow
        },
        'NO-Hardhat': {
            'min_confidence': 0.12,
            'min_size': 0.0005,
            'color': (0, 165, 255)   # Orange
        },
        'NO-Safety Vest': {
            'min_confidence': 0.12,
            'min_size': 0.0005,
            'color': (0, 192, 255)   # Light Orange
        },
        'machinery': {
            'min_confidence': 0.15,
            'min_size': 0.001,
            'color': (255, 0, 0)     # Blue
        }
    }
}

# Initialize the model with better parameters for small object detection
print("Loading YOLO model...")
model = YOLO(CONFIG['model_path'])
print("Model loaded successfully")

# Print model architecture info
print("\nModel Architecture:")
print(f"Model type: {type(model.model).__name__}")
print(f"Number of classes: {model.model.nc}")
print(f"Input size: {model.model.stride}")

def enhance_image(image):
    """Enhance image for better small object detection"""
    if image is None:
        raise ValueError("Input image is None")
        
    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Input image must be a 3-channel BGR image")
    
    # Increase contrast slightly
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L channel with increased clip limit
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    # Merge the enhanced L channel back with A and B channels
    limg = cv2.merge((cl, a, b))
    
    # Convert back to BGR color space
    enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    # Apply gamma correction
    gamma = 1.2
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    
    return cv2.LUT(enhanced, table)
    
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    
    # Split the LAB image into L, A, and B channels
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    # Merge the enhanced L channel back with A and B channels
    limg = cv2.merge((cl, a, b))
    
    # Convert back to BGR color space
    enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    # Apply sharpening
    kernel = np.array([[-1, -1, -1],
                      [-1,  9, -1],
                      [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    
    return sharpened

def process_detection(box, conf, cls_id, frame, metrics):
    """Process a single detection and update metrics."""
    try:
        x1, y1, x2, y2 = map(int, box)
        class_id = int(cls_id)
        class_name = CONFIG['class_names'].get(class_id, f"Unknown-{class_id}")
        
        # Debug print
        print(f"\n[DEBUG] Processing detection:")
        print(f"- Class ID: {class_id} ({class_name})")
        print(f"- Confidence: {conf:.4f}")
        print(f"- Bounding box: ({x1}, {y1}, {x2}, {y2})")
        
        # Define violation classes with their variations
        violation_classes = {
            'NO-Hardhat': 'No Hardhat',
            'NO-Hardhats': 'No Hardhat',
            'NO-Mask': 'No Mask',
            'NO-Safety Vest': 'No Safety Vest',
            'NO-Vest': 'No Safety Vest',
            'Person-No-Hardhat': 'No Hardhat',
            'Person-No-Vest': 'No Safety Vest'
        }
        
        # Check if this is a violation
        violation_type = violation_classes.get(class_name)
        is_violation = violation_type is not None
        
        # Set color based on violation status
        color = CONFIG['colors']['violation'] if is_violation else CONFIG['colors']['safe']
        
        # Update metrics if it's a violation
        if is_violation:
            print(f"[VIOLATION] {violation_type} detected with confidence {conf:.2f}")
            
            # Update specific violation counter
            if 'hardhat' in violation_type.lower():
                metrics['violations']['no_hardhat'] += 1
            elif 'mask' in violation_type.lower():
                metrics['violations']['no_mask'] += 1
            elif 'vest' in violation_type.lower():
                metrics['violations']['no_safety_vest'] += 1
                
            metrics['violations']['total'] += 1
            
            # Add to violation details
            metrics['violations']['details'].append({
                'type': violation_type,
                'confidence': float(conf),
                'bbox': [x1, y1, x2, y2],
                'class': class_name
            })
        
        # Draw bounding box and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Prepare label text
        label = f"{class_name} {conf:.2f}"
        if is_violation:
            label = f"VIOLATION: {label}"
        
        # Add label to the image
        cv2.putText(frame, label, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return frame
        
    except Exception as e:
        print(f"Error in process_detection: {str(e)}")
        return frame

    return frame

def analyze_image(image_path, output_dir=CONFIG['output_dir']):
    """Analyze a single image for safety violations with enhanced small object detection."""
    try:
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Read image
        print(f"\nProcessing image: {image_path}")
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Could not read image: {image_path}")
            
        # Print image info
        print(f"Original image size: {frame.shape[1]}x{frame.shape[0]}")
        
        # Print current configuration
        print("\nCurrent Configuration:")
        print(f"- Confidence threshold: {CONFIG['confidence_threshold']}")
        print(f"- IOU threshold: {CONFIG['iou_threshold']}")
        print(f"- Image size: {CONFIG['img_size']}")
        
        # Enhance image for better small object detection
        print("Enhancing image for better detection...")
        enhanced_frame = enhance_image(frame)
        
        # Create a copy for annotation
        annotated_frame = frame.copy()
        
        # Initialize metrics
        metrics = {
            'violations': {
                'total': 0,
                'no_hardhat': 0,
                'no_mask': 0,
                'no_safety_vest': 0,
                'details': []
            }
        }

        # Run inference with enhanced settings for small objects
        print("\nRunning inference with enhanced settings...")
        try:
            # Convert to RGB if needed (YOLO expects RGB)
            if enhanced_frame.shape[2] == 4:  # If image has alpha channel
                enhanced_frame = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGRA2BGR)
            
            # Convert to RGB
            rgb_frame = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB)
            
            print(f"Input shape: {rgb_frame.shape}")
            print(f"Input dtype: {rgb_frame.dtype}")
            print(f"Input range: {rgb_frame.min()} - {rgb_frame.max()}")
            
            # Run inference with class-specific settings
            print("\nRunning detection with the following settings:")
            print(f"- Confidence threshold: {CONFIG['confidence_threshold']}")
            print(f"- Class-specific thresholds: { {k: v['min_confidence'] for k, v in CONFIG['class_settings'].items()} }")
            
            # First pass: Run detection with standard settings
            results = model(
                rgb_frame,
                imgsz=CONFIG['img_size'],
                conf=CONFIG['confidence_threshold'],
                iou=CONFIG['iou_threshold'],
                agnostic_nms=CONFIG['agnostic_nms'],
                max_det=CONFIG['max_det'],
                verbose=True  # Show detailed output
            )
            
            # Second pass: If no persons detected, try with even lower confidence
            if not any(CONFIG['class_names'].get(int(cls_id), '') == 'Person' 
                      for r in results for cls_id in r.boxes.cls.cpu().numpy()):
                print("\nNo persons detected in first pass. Trying with lower confidence...")
                results = model(
                    rgb_frame,
                    imgsz=CONFIG['img_size'],
                    conf=0.05,  # Very low confidence for second pass
                    iou=0.2,    # Lower IoU for second pass
                    agnostic_nms=False,  # Class-specific NMS
                    max_det=CONFIG['max_det']
                )
            print(f"Inference completed. Number of results: {len(results) if hasattr(results, '__len__') else 'N/A'}")
        except Exception as e:
            print(f"Error during model inference: {str(e)}")
            print("Model output type:", type(results) if 'results' in locals() else 'N/A')
            if 'results' in locals() and hasattr(results, '__dict__'):
                print("Model output attributes:", dir(results))
            raise
        
        print(f"Found {len(results)} detection results")

        # Process detections with detailed logging
        print("\n" + "="*50)
        print("PROCESSING DETECTIONS")
        print("="*50)
        print(f"Model output type: {type(results)}")
        print(f"Number of results: {len(results) if hasattr(results, '__len__') else 'N/A'}")
        
        # Initialize detection counters
        total_detections = 0
        person_detections = 0
        violation_detections = 0
        
        for i, result in enumerate(results):
            print(f"\n--- Result {i+1} ---")
            
            # Check if we have detections
            if not hasattr(result, 'boxes') or len(result.boxes) == 0:
                print("\n--- No detections in this result ---")
                continue
                
            print(f"\n--- Processing detections in result {i+1} ---")
            print(f"Number of boxes: {len(result.boxes)}")
            
            # Get detection data with error handling
            try:
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                cls_ids = result.boxes.cls.cpu().numpy()
                
                print(f"Found {len(boxes)} potential detections")
                
                # Sort detections by confidence (highest first)
                detections = sorted(zip(boxes, confs, cls_ids), 
                                 key=lambda x: x[1], 
                                 reverse=True)
                
                for j, (box, conf, cls_id) in enumerate(detections):
                    total_detections += 1
                    class_name = CONFIG['class_names'].get(int(cls_id), f"Unknown-{int(cls_id)}")
                    
                    # Calculate box area
                    x1, y1, x2, y2 = box
                    box_area = (x2 - x1) * (y2 - y1)
                    img_area = frame.shape[0] * frame.shape[1]
                    box_ratio = box_area / img_area
                    
                    print(f"\n  Detection {j+1}:")
                    print(f"  - Class: {class_name} (ID: {cls_id})")
                    print(f"  - Confidence: {conf:.4f} (Threshold: {CONFIG['confidence_threshold']})")
                    print(f"  - Bounding box: {box}")
                    print(f"  - Box area: {box_area:.1f} px² ({box_ratio*100:.2f}% of image)")
                    
                    # Track person detections
                    if 'person' in class_name.lower():
                        person_detections += 1
                    
                    # Process if above confidence threshold
                    if conf > CONFIG['confidence_threshold']:
                        print("  - Processing detection (above threshold)")
                        annotated_frame = process_detection(
                            box, conf, cls_id, annotated_frame, metrics)
                        if 'no-' in class_name.lower():
                            violation_detections += 1
                    else:
                        print(f"  - Skipping detection (confidence {conf:.4f} <= {CONFIG['confidence_threshold']})")
            
            except Exception as e:
                print(f"Error processing detections: {str(e)}")
                continue
    
        # Print detection summary
        print("\n" + "="*50)
        print("DETECTION SUMMARY")
        print("="*50)
        print(f"Total detections: {total_detections}")
        print(f"Person detections: {person_detections}")
        print(f"Violation detections: {violation_detections}")
        print(f"Total violations: {metrics['violations']['total']}")
        
        # Add summary to image
        summary_text = [
            f"Violations: {metrics['violations']['total']}",
            f"No Hardhat: {metrics['violations']['no_hardhat']}",
            f"No Mask: {metrics['violations']['no_mask']}",
            f"No Vest: {metrics['violations']['no_safety_vest']}"
        ]

        y_offset = 30
        for i, text in enumerate(summary_text):
            color = CONFIG['colors']['text']
            if 'Violations:' in text and metrics['violations']['total'] > 0:
                color = CONFIG['colors']['violation']
            cv2.putText(annotated_frame, text, (10, y_offset + i*25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Save annotated image
        output_path = os.path.join(output_dir, f"detected_{os.path.basename(image_path)}")
        if not cv2.imwrite(output_path, annotated_frame):
            raise ValueError(f"Failed to save output image: {output_path}")

        return {
            'image_path': image_path,
            'output_path': output_path,
            'violations': metrics['violations'],
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

    except Exception as e:
        print(f"Error processing {image_path}: {str(e)}")
        return None

def analyze_images_in_folder(folder_path, output_dir=CONFIG['output_dir']):
    """Analyze all images in a folder."""
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = [f for f in os.listdir(folder_path)
                  if os.path.splitext(f)[1].lower() in image_extensions]

    if not image_files:
        print(f"No image files found in {folder_path}")
        return []

    print(f"Found {len(image_files)} images to process...")

    results = []
    for i, img_file in enumerate(image_files, 1):
        img_path = os.path.join(folder_path, img_file)
        print(f"Processing {i}/{len(image_files)}: {img_file}")

        result = analyze_image(img_path, output_dir)
        if result:
            results.append(result)

    return results

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Analyze images for safety violations.')
    parser.add_argument('--source', type=str, required=True,
                        help='Path to image or directory containing images')
    parser.add_argument('--output', type=str, default=CONFIG['output_dir'],
                        help='Output directory for results')

    args = parser.parse_args()

    if os.path.isfile(args.source):
        # Process single image
        result = analyze_image(args.source, args.output)
        if result:
            print(f"\nAnalysis complete. Results saved to: {result['output_path']}")
    elif os.path.isdir(args.source):
        # Process directory of images
        results = analyze_images_in_folder(args.source, args.output)
        if results:
            print(f"\nProcessed {len(results)} images. Results saved to: {args.output}")
    else:
        print(f"Error: {args.source} is not a valid file or directory")