import os
import glob
from run_detection import detect_ppe
from run_video_detection import process_video

def test_all_media():
    # Create output directories if they don't exist
    os.makedirs('output/images', exist_ok=True)
    os.makedirs('output/videos', exist_ok=True)
    
    # Test directory path
    test_dir = 'source_files/css-data/test'
    
    # Process all images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.jfif']
    for ext in image_extensions:
        for img_path in glob.glob(os.path.join(test_dir, 'images', '**', ext), recursive=True):
            print(f"\nProcessing image: {img_path}")
            try:
                detect_ppe(img_path, os.path.join('output', 'images', os.path.basename(img_path)))
            except Exception as e:
                print(f"Error processing {img_path}: {str(e)}")
    
    # Process all videos
    video_extensions = ['*.mp4', '*.avi', '*.mov']
    for ext in video_extensions:
        for vid_path in glob.glob(os.path.join(test_dir, '**', ext), recursive=True):
            # Skip if the file is in the labels directory
            if 'labels' in vid_path:
                continue
                
            print(f"\nProcessing video: {vid_path}")
            output_path = os.path.join('output', 'videos', os.path.basename(vid_path))
            try:
                process_video(vid_path, output_path)
            except Exception as e:
                print(f"Error processing {vid_path}: {str(e)}")
    
    print("\nAll media processing completed! Check the 'output' folder for results.")

if __name__ == "__main__":
    test_all_media()
