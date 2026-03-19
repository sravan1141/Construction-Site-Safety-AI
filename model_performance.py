import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from ultralytics import YOLO
import cv2

class ModelAnalyzer:
    def __init__(self, model_path='models/best.pt'):
        self.model = YOLO(model_path)
        self.metrics = {
            'inference_times': [],
            'confidences': [],
            'detections': [],
            'class_counts': {}
        }
        
    def analyze_image(self, image_path):
        """Analyze a single image and collect metrics."""
        try:
            img = cv2.imread(image_path)
            if img is None:
                print(f"Could not read image: {image_path}")
                return
                
            # Run inference
            start_time = cv2.getTickCount()
            results = self.model(img, verbose=False)
            inference_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency() * 1000  # ms
            
            # Process detections
            detections = results[0].boxes.data.cpu().numpy()
            
            # Update metrics
            self.metrics['inference_times'].append(inference_time)
            self.metrics['detections'].append(len(detections))
            
            for det in detections:
                conf = float(det[4])
                cls_id = int(det[5])
                
                self.metrics['confidences'].append(conf)
                self.metrics['class_counts'][cls_id] = self.metrics['class_counts'].get(cls_id, 0) + 1
                
            return True
            
        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            return False
    
    def generate_report(self, output_dir='output/reports'):
        """Generate a performance report with visualizations."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Calculate statistics
        stats = {
            'total_images': len(self.metrics['inference_times']),
            'avg_inference_time': np.mean(self.metrics['inference_times']) if self.metrics['inference_times'] else 0,
            'avg_confidence': np.mean(self.metrics['confidences']) if self.metrics['confidences'] else 0,
            'total_detections': len(self.metrics['confidences']),
            'detections_per_image': len(self.metrics['confidences']) / len(self.metrics['inference_times']) if self.metrics['inference_times'] else 0,
            'class_distribution': {str(cls_id): count for cls_id, count in self.metrics['class_counts'].items()}
        }
        
        # Save metrics to JSON
        with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
            json.dump(stats, f, indent=2)
        
        # Generate visualizations
        self._create_visualizations(stats, output_dir)
        
        # Generate HTML report
        self._generate_html_report(stats, output_dir)
        
        return stats
    
    def _create_visualizations(self, stats, output_dir):
        """Create visualizations of the metrics."""
        # 1. Inference time distribution
        if self.metrics['inference_times']:
            plt.figure(figsize=(10, 6))
            sns.histplot(self.metrics['inference_times'], kde=True)
            plt.axvline(stats['avg_inference_time'], color='r', linestyle='--', 
                       label=f'Mean: {stats["avg_inference_time"]:.2f}ms')
            plt.xlabel('Inference Time (ms)')
            plt.ylabel('Frequency')
            plt.title('Inference Time Distribution')
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'inference_times.png'))
            plt.close()
        
        # 2. Confidence distribution
        if self.metrics['confidences']:
            plt.figure(figsize=(10, 6))
            sns.histplot(self.metrics['confidences'], kde=True, bins=20)
            plt.axvline(stats['avg_confidence'], color='r', linestyle='--', 
                       label=f'Mean: {stats["avg_confidence"]:.2f}')
            plt.xlabel('Confidence Score')
            plt.ylabel('Frequency')
            plt.title('Confidence Score Distribution')
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'confidence_scores.png'))
            plt.close()
        
        # 3. Class distribution
        if self.metrics['class_counts']:
            class_names = {
                0: 'Hardhat', 1: 'Mask', 2: 'NO-Hardhat', 3: 'NO-Mask',
                4: 'NO-Safety Vest', 5: 'Person', 6: 'Safety Cone',
                7: 'Safety Vest', 8: 'Machinery', 9: 'Vehicle'
            }
            
            # Sort by count
            sorted_classes = sorted(self.metrics['class_counts'].items(), 
                                 key=lambda x: x[1], reverse=True)
            
            classes = [f"{class_names.get(cls_id, f'Class {cls_id}')}" for cls_id, _ in sorted_classes]
            counts = [count for _, count in sorted_classes]
            
            plt.figure(figsize=(12, 6))
            sns.barplot(x=classes, y=counts)
            plt.xticks(rotation=45, ha='right')
            plt.xlabel('Class')
            plt.ylabel('Count')
            plt.title('Detections by Class')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'class_distribution.png'))
            plt.close()
    
    def _generate_html_report(self, stats, output_dir):
        """Generate an HTML report with metrics and visualizations."""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Model Performance Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; margin: 20px; }}
                h1, h2, h3 {{ color: #2c3e50; }}
                .header {{ background-color: #f8f9fa; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; }}
                .metrics-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
                    gap: 20px;
                    margin: 20px 0;
                }}
                .metric-card {{
                    background: #fff;
                    border-radius: 5px;
                    padding: 15px;
                    box-shadow: 0 2px 5px rgba(0,0,0,0.1);
                }}
                .metric-value {{
                    font-size: 24px;
                    font-weight: bold;
                    color: #2c3e50;
                    margin: 10px 0;
                }}
                .visualization {{ 
                    margin: 20px 0;
                    text-align: center;
                }}
                .visualization img {{
                    max-width: 100%;
                    height: auto;
                    border: 1px solid #ddd;
                    border-radius: 5px;
                }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Model Performance Report</h1>
                <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            
            <div class="section">
                <h2>1. Performance Summary</h2>
                <div class="metrics-grid">
                    <div class="metric-card">
                        <h3>Images Processed</h3>
                        <div class="metric-value">{stats['total_images']}</div>
                    </div>
                    <div class="metric-card">
                        <h3>Avg. Inference Time</h3>
                        <div class="metric-value">{stats['avg_inference_time']:.2f} ms</div>
                        <div>~{1000/stats['avg_inference_time']:.1f} FPS</div>
                    </div>
                    <div class="metric-card">
                        <h3>Avg. Confidence</h3>
                        <div class="metric-value">{stats['avg_confidence']:.2%}</div>
                    </div>
                    <div class="metric-card">
                        <h3>Total Detections</h3>
                        <div class="metric-value">{stats['total_detections']}</div>
                        <div>{stats['detections_per_image']:.1f} per image</div>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>2. Performance Visualizations</h2>
                
                <div class="visualization">
                    <h3>Inference Time Distribution</h3>
                    <img src="./inference_times.png" alt="Inference Time Distribution">
                </div>
                
                <div class="visualization">
                    <h3>Confidence Score Distribution</h3>
                    <img src="./confidence_scores.png" alt="Confidence Score Distribution">
                </div>
                
                <div class="visualization">
                    <h3>Detections by Class</h3>
                    <img src="./class_distribution.png" alt="Class Distribution">
                </div>
            </div>
            
            <div class="section">
                <h2>3. Class Distribution</h2>
                <ul>
        """
        
        # Add class distribution
        for cls_id, count in sorted(stats['class_distribution'].items(), 
                                  key=lambda x: x[1], reverse=True):
            class_name = {
                '0': 'Hardhat', '1': 'Mask', '2': 'NO-Hardhat', '3': 'NO-Mask',
                '4': 'NO-Safety Vest', '5': 'Person', '6': 'Safety Cone',
                '7': 'Safety Vest', '8': 'Machinery', '9': 'Vehicle'
            }.get(str(cls_id), f'Class {cls_id}')
            
            html += f'<li>{class_name}: {count} detections</li>\n'
        # Close HTML
        html += """
                </ul>
            </div>
            
            <div class="section" style="margin-top: 50px; padding: 20px; text-align: center; color: #666; font-size: 0.9em;">
                <p>Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
        </body>
        </html>
        """
        
        # Save HTML report
        with open(os.path.join(output_dir, 'report.html'), 'w') as f:
            f.write(html)

def analyze_images(image_paths, output_dir='output/reports'):
    """
    Analyze multiple images and generate a performance report.
    
    Args:
        image_paths (list): List of image paths to analyze
        output_dir (str): Directory to save the report
    """
    analyzer = ModelAnalyzer()
    
    print(f"Analyzing {len(image_paths)} images...")
    for i, img_path in enumerate(image_paths, 1):
        print(f"Processing {i}/{len(image_paths)}: {os.path.basename(img_path)}")
        analyzer.analyze_image(img_path)
    
    print("\nGenerating report...")
    report = analyzer.generate_report(output_dir)
    
    print(f"\nAnalysis complete! Report saved to: {os.path.abspath(output_dir)}")
    print(f"- HTML Report: {os.path.join(output_dir, 'report.html')}")
    print(f"- JSON Metrics: {os.path.join(output_dir, 'metrics.json')}")
    
    return report

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze model performance on images.')
    parser.add_argument('--source', type=str, required=True,
                       help='Path to image or directory containing images')
    parser.add_argument('--output', type=str, default='output/reports',
                       help='Output directory for the report')
    
    args = parser.parse_args()
    
    # Get list of images
    if os.path.isfile(args.source):
        image_paths = [args.source]
    elif os.path.isdir(args.source):
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_paths = [
            os.path.join(args.source, f) for f in os.listdir(args.source)
            if os.path.splitext(f)[1].lower() in image_extensions
        ]
    else:
        raise ValueError(f"Source must be a file or directory: {args.source}")
    
    if not image_paths:
        print(f"No images found in {args.source}")
    else:
        analyze_images(image_paths, args.output)
