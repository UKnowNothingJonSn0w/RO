from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model(source=0, show=True)