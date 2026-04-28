if __name__ == '__main__':

    from ultralytics import YOLO
# Load a model
    model = YOLO(r"C:\Code\MW\runs\detect\train\weights\best.pt")  

    # Run batched inference on a list of images
    results = model.predict(r"C:\Code\MW\Dataset\test\images\*.jpg",save=True)  # return a list of Results objects

    # # Process results list
    # for result in results:
    #     boxes = result.boxes  # Boxes object for bounding box outputs
    #     result.show()  # display to screen