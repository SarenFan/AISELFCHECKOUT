from ultralytics import YOLO

def main():
    print("=== BẮT ĐẦU QUÁ TRÌNH HUẤN LUYỆN MODEL AI SELF-CHECKOUT ===")
    
    # 1. Tải model YOLOv8 cỡ nhỏ (chạy nhanh trên GTX 1660 Super)
    # Nếu máy tải báo thiếu file, nó sẽ tự động download yolov8s.pt từ internet
    model = YOLO("yolov8s.pt") 

    # 2. Bắt đầu train
    # THAY ĐỔI ĐƯỜNG DẪN data="..." THÀNH ĐƯỜNG DẪN TỚI FILE data.yaml CỦA BẠN
    results = model.train(
        data="dataset/data.yaml", # Hãy đảm bảo bạn có thư mục dataset chứa file data.yaml ở đây
        epochs=50,                # Số vòng lặp học (nếu gấp có thể để 30 hoặc 50)
        imgsz=640,                # Kích thước ảnh chuẩn
        batch=8,                  # Số ảnh xử lý mỗi lần (GTX 1660 Super dư sức chạy batch=16, nếu bị lỗi VRAM thì giảm xuống 8 hoặc 4)
        device="0",               # "0" nghĩa là dùng Card màn hình (GPU) đầu tiên
        
        # --- CÁC CHIÊU TRÒ CHỐNG NHẬN DIỆN NHẦM (AUGMENTATION) ---
        hsv_h=0.015,  # Thay đổi màu nhẹ
        hsv_s=0.7,    # Đổi độ chói (để quen với ánh sáng siêu thị)
        hsv_v=0.4,    # Đổi độ sáng tối
        degrees=10.0, # Xoay ảnh nhẹ
        translate=0.1,
        scale=0.5,
        shear=2.0,
        mosaic=1.0,   # BẮT BUỘC: Trộn 4 ảnh thành 1 để học cách các sản phẩm nằm đè lên nhau
        mixup=0.1,    # Trộn màu ảnh
        
        # Lưu tên project
        project="AI_SelfCheckout_Training",
        name="model_v2"
    )
    
    print("=== HOÀN THÀNH HUẤN LUYỆN! ===")
    print("File model tốt nhất của bạn đã được lưu tại: AI_SelfCheckout_Training/model_v2/weights/best.pt")

if __name__ == '__main__':
    # Bắt buộc phải có if __name__ == '__main__' khi chạy đa tiến trình trên Windows
    main()
