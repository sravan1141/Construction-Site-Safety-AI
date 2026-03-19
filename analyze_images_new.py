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
    'confidence_threshold': 0.5,
    'output_dir': 'output/images',
    'report_dir': 'output/reports',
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
        'warning': (0, 255, 255),    # Yellow
        'text': (255, 255, 255)      # White
    }
}

# Initialize the model
model = YOLO(CONFIG['model_path'])

def calculate_metrics(tp, fp, fn):
    """Calculate precision, recall, F1-score, and accuracy."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
    return precision, recall, f1, accuracy

def process_detection(box, conf, cls_id, frame, metrics):
    """Process a single detection and update metrics."""
    x1, y1, x2, y2 = map(int, box)
    class_name = CONFIG['class_names'].get(int(cls_id), f"Unknown-{int(cls_id)}")
    
    # Update metrics
    metrics['detection_confidence'].append(conf)
    
    # Check for violations
    is_violation = class_name in ['NO-Hardhat', 'NO-Mask', 'NO-Safety Vest']
    violation_type = None
    color = CONFIG['colors']['safe']
    
    if class_name == 'NO-Hardhat':
        violation_type = 'No Hardhat'
        metrics['violations']['no_hardhat'] += 1
        metrics['violations']['total'] += 1
        color = CONFIG['colors']['violation']
    elif class_name == 'NO-Mask':
        violation_type = 'No Mask'
        metrics['violations']['no_mask'] += 1
        metrics['violations']['total'] += 1
        color = CONFIG['colors']['violation']
    elif class_name == 'NO-Safety Vest':
        violation_type = 'No Safety Vest'
        metrics['violations']['no_safety_vest'] += 1
        metrics['violations']['total'] += 1
        color = CONFIG['colors']['violation']
    
    # Draw bounding box and label
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    label = f"{class_name} {conf:.2f}"
    if is_violation:
        label = f"VIOLATION: {label}"
        metrics['violations']['details'].append({
            'type': violation_type,
            'confidence': float(conf),
            'bbox': [x1, y1, x2, y2],
            'class': class_name
        })
    
    cv2.putText(frame, label, (x1, y1 - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return is_violation

def analyze_image(image_path, output_dir=CONFIG['output_dir']):
    """Analyze a single image for safety violations."""
    try:
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Read image
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Could not read image: {image_path}")
            
        annotated_frame = frame.copy()
        
        # Initialize metrics
        metrics = {
            'violations': {
                'total': 0,
                'no_hardhat': 0,
                'no_mask': 0,
                'no_safety_vest': 0,
                'details': []
            },
            'accuracy_metrics': {
                'true_positives': 0,
                'false_positives': 0,
                'false_negatives': 0,
                'precision': 0,
                'recall': 0,
                'f1_score': 0,
                'accuracy': 0
            },
            'inference_time_ms': 0,
            'detection_confidence': []
        }
        
        # Run inference
        start_time = cv2.getTickCount()
        results = model(frame, verbose=False)
        metrics['inference_time_ms'] = (cv2.getTickCount() - start_time) / cv2.getTickFrequency() * 1000
        
        # Process detections
        for result in results:
            if hasattr(result, 'boxes') and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                cls_ids = result.boxes.cls.cpu().numpy()
                
                for box, conf, cls_id in zip(boxes, confs, cls_ids):
                    if conf > CONFIG['confidence_threshold']:
                        is_violation = process_detection(box, conf, cls_id, annotated_frame, metrics)
                        if is_violation:
                            metrics['accuracy_metrics']['true_positives'] += 1
                        else:
                            metrics['accuracy_metrics']['false_positives'] += 1
        
        # Calculate metrics
        precision, recall, f1, accuracy = calculate_metrics(
            metrics['accuracy_metrics']['true_positives'],
            metrics['accuracy_metrics']['false_positives'],
            metrics['accuracy_metrics']['false_negatives']
        )
        
        metrics['accuracy_metrics'].update({
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'accuracy': accuracy,
            'average_confidence': np.mean(metrics['detection_confidence']) if metrics['detection_confidence'] else 0
        })
        
        # Add summary to image
        summary_text = [
            f"Violations: {metrics['violations']['total']}",
            f"No Hardhat: {metrics['violations']['no_hardhat']}",
            f"No Mask: {metrics['violations']['no_mask']}",
            f"No Vest: {metrics['violations']['no_safety_vest']}",
            f"Accuracy: {metrics['accuracy_metrics']['accuracy']:.2f}",
            f"Precision: {metrics['accuracy_metrics']['precision']:.2f}",
            f"Recall: {metrics['accuracy_metrics']['recall']:.2f}",
            f"F1: {metrics['accuracy_metrics']['f1_score']:.2f}",
            f"Inference: {metrics['inference_time_ms']:.1f}ms"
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
            'accuracy_metrics': metrics['accuracy_metrics'],
            'inference_time_ms': metrics['inference_time_ms'],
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

def generate_summary_report(results, output_dir):
    """Generate a summary report of all violations found."""
    if not results:
        print("No results to generate report")
        return
    
    # Initialize summary
    summary = {
        'total_images': len(results),
        'total_violations': 0,
        'violation_types': defaultdict(int),
        'images_with_violations': 0,
        'violations_per_image': []
    }
    
    # Process results
    for result in results:
        violations = result['violations']
        if violations['total'] > 0:
            summary['images_with_violations'] += 1
            summary['total_violations'] += violations['total']
            
            for detail in violations['details']:
                summary['violation_types'][detail['type']] += 1
            
            summary['violations_per_image'].append({
                'image': result['image_path'],
                'total_violations': violations['total'],
                'violations': [d['type'] for d in violations['details']]
            })
    
    # Generate report
    report = {
        'report_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'summary': {
            'total_images_processed': summary['total_images'],
            'images_with_violations': summary['images_with_violations'],
            'percentage_with_violations': f"{(summary['images_with_violations'] / summary['total_images'] * 100):.1f}%" 
                                         if summary['total_images'] > 0 else "0%",
            'total_violations_found': summary['total_violations'],
            'average_violations_per_image': f"{summary['total_violations'] / summary['images_with_violations']:.2f}" 
                                          if summary['images_with_violations'] > 0 else "0",
            'violation_types': dict(summary['violation_types'])
        },
        'detailed_results': [
            {
                'image': r['image_path'],
                'output_image': r['output_path'],
                'timestamp': r['timestamp'],
                'violations': r['violations']
            }
            for r in results if r['violations']['total'] > 0
        ]
    }
    
    # Save report
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, 'violation_summary.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Print summary
    print("\n" + "="*50)
    print("VIOLATION SUMMARY REPORT")
    print("="*50)
    print(f"Total Images Processed: {report['summary']['total_images_processed']}")
    print(f"Images with Violations: {report['summary']['images_with_violations']} "
          f"({report['summary']['percentage_with_violations']})")
    print(f"Total Violations Found: {report['summary']['total_violations_found']}")
    print("\nViolation Types:")
    for v_type, count in report['summary']['violation_types'].items():
        print(f"  - {v_type}: {count}")
    print(f"\nDetailed report saved to: {os.path.abspath(report_path)}")
    print("="*50 + "\n")
    
    return report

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
            generate_summary_report(results, os.path.dirname(args.output) or '.')
    else:
        print(f"Error: {args.source} is not a valid file or directory")
