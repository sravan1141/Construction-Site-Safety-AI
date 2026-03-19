from ultralytics import YOLO
import os

def train_model():
    # Create a YOLO model
    model = YOLO('yolov8n.pt')  # Load a pre-trained YOLOv8n model
    
    # Define the data configuration file path using absolute path
    data_config = os.path.abspath('data/data.yaml')
    
    # Train the model
    results = model.train(
        data=data_config,
        epochs=100,
        imgsz=640,
        batch=16,
        device='cpu',  # Using CPU for training
        project='runs',
        name='ppe_detection',
        exist_ok=True
    )
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save the trained model with absolute path
    model_path = os.path.abspath('models/best.pt')
    model.save(model_path)
    print(f"Training completed! Model saved to '{model_path}'")

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('runs', exist_ok=True)
    
    print("Starting model training...")
    train_model()
