from ultralytics import YOLO

if __name__ == '__main__':

    model = YOLO('D:/yolo/yolov10n.pt')

    model.train(
        data='D:/yolo/ultralytics-main/data.yaml',  
        epochs=600,  
        batch=4,     
        imgsz=640,   
        save=True,   
        save_period=1,  
        patience=30,    
        amp=False       
    )

