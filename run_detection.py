from ultralytics import YOLO
import cv2
import os

def detect_ppe(image_path, output_path=None):
    """
    Run object detection on an image and save the results.
    
    Args:
        image_path (str): Path to the input image
        output_path (str, optional): Path to save the output image. If None, a default path will be used.
    """
    # Load the custom trained model
    model = YOLO('models/best.pt')
    
    # Run inference on the image
    results = model(image_path)
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path) if output_path else 'output', exist_ok=True)
    
    # Save the results
    for i, result in enumerate(results):
        # If output_path is not provided, use a default path
        if output_path is None:
            output_path = f'output/detection_result_{os.path.basename(image_path)}'
        
        # If output_path is a directory, append the filename
        if os.path.isdir(output_path):
            output_path = os.path.join(output_path, f'detection_{os.path.basename(image_path)}')
        
        # Save the result
        result.save(filename=output_path)
        print(f"Results saved to {os.path.abspath(output_path)}")
        return output_path

if __name__ == "__main__":
    # Test the model on a sample image
    test_image = 'source_files/construction-safety.jpg'
    if os.path.exists(test_image):
        print(f"Running detection on {test_image}")
        detect_ppe(test_image)
    else:
        print(f"Test image not found at {test_image}")
        print("Please make sure the file exists.")
