from ultralytics import YOLO

if __name__ == '__main__':
    
    model = YOLO("yolo26n.pt")

    result = model.train(
        data="train_source.yaml",
        epochs=10
    )