
if __name__ == '__main__':
    from ultralytics import YOLO
# Load a model
    model = YOLO(r"C:\Code\MW\runs\detect\train\weights\best.pt")


    # Validate with a custom dataset
    metrics = model.val(data=r"C:\Code\MW\valid_source.yaml")
    print(metrics.box.map)  # map50-95