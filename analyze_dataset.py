import os
import csv
from collections import defaultdict

# Class ID to name mapping from data.yaml
CLASS_NAMES = {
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
}

def analyze_labels(labels_dir, output_csv=None):
    class_counts = defaultdict(int)
    total_boxes = 0
    
    # Count class instances
    for filename in os.listdir(labels_dir):
        if filename.endswith('.txt'):
            filepath = os.path.join(labels_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:  # Check if line is not empty
                            try:
                                class_id = int(parts[0])
                                class_counts[class_id] += 1
                                total_boxes += 1
                            except (ValueError, IndexError):
                                continue  # Skip malformed lines
            except Exception as e:
                print(f"Error processing {filename}: {str(e)}")
                continue
    
    # Calculate percentages
    results = []
    for class_id in sorted(class_counts.keys()):
        count = class_counts[class_id]
        percentage = (count / total_boxes) * 100 if total_boxes > 0 else 0
        class_name = CLASS_NAMES.get(class_id, f"Unknown ({class_id})")
        results.append({
            'Class ID': class_id,
            'Class Name': class_name,
            'Count': count,
            'Percentage': f"{percentage:.1f}%"
        })
    
    # Add total row if we have results
    if results:
        results.append({
            'Class ID': 'TOTAL',
            'Class Name': 'All Classes',
            'Count': total_boxes,
            'Percentage': '100%' if total_boxes > 0 else '0%'
        })
    
    # Print results
    print("\nClass Distribution Analysis")
    print("=" * 50)
    print(f"{'Class ID':<10} {'Class Name':<15} {'Count':<10} {'Percentage':<10}")
    print("-" * 50)
    
    for item in results[:-1] if results else []:  # Exclude total row from this print
        print(f"{item['Class ID']:<10} {item['Class Name']:<15} {item['Count']:<10} {item['Percentage']:<10}")
    
    if results:
        print("-" * 50)
        print(f"Total bounding boxes: {total_boxes}")
    
    # Save to CSV if output path is provided
    if output_csv and results:
        try:
            with open(output_csv, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
            print(f"\nResults saved to: {os.path.abspath(output_csv)}")
        except Exception as e:
            print(f"Error saving to CSV: {str(e)}")

if __name__ == "__main__":
    # Paths - using absolute paths for reliability
    project_root = os.path.dirname(os.path.abspath(__file__))
    labels_dir = os.path.join(project_root, 'source_files', 'css-data', 'train', 'labels')
    output_csv = os.path.join(project_root, 'class_distribution.csv')
    
    print(f"Analyzing labels in: {labels_dir}")
    analyze_labels(labels_dir, output_csv)
