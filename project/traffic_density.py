import cv2
from ultralytics import YOLO
import numpy as np

# Load YOLOv8 model (use 'yolov8n.pt' for nano, or fine-tuned vehicle model)
model = YOLO('yolov8n.pt')  # Download from Ultralytics or use repo's .pt

# Open video (replace with '0' for webcam)
cap = cv2.VideoCapture('demo.mp4')  # Or your traffic video

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run inference on frame
    results = model(frame, classes=[2, 3, 5, 7])  # Cars=2, motos=3, trucks=5, buses=7
    
    # Count vehicles
    vehicle_count = len(results[0].boxes)
    
    # Density logic (customize thresholds)
    if vehicle_count < 5:
        density = "Low"
    elif vehicle_count < 15:
        density = "Medium"
    else:
        density = "High"
    
    # Annotate frame
    annotated = results[0].plot()
    cv2.putText(annotated, f'Vehicles: {vehicle_count} | Density: {density}', 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow('Traffic Density Analysis', annotated)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
