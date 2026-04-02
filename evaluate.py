from ultralytics import YOLO

def main():
    print("=== BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH (VALIDATION) ===")
    
    # 1. Tải mô hình tốt nhất bạn đang có
    model = YOLO("AI_SelfCheckout_best.pt")

    # 2. Chạy hàm val() để đánh giá trên tập cấu hình data.yaml
    metrics = model.val(data="dataset/data.yaml")

    # 3. In ra các thông số mAP
    print("\n--- TÓM TẮT ĐỘ CHÍNH XÁC ---")
    print(f"mAP@50    : {metrics.box.map50:.4f}")
    print(f"mAP@50-95 : {metrics.box.map:.4f}")

if __name__ == '__main__':
    main()
