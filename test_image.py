import cv2
import argparse
import urllib.request
import numpy as np
import os
import glob
import random
from ultralytics import YOLO

def url_to_image(url):
    try:
        # Thêm header User-Agent để tránh bị chặn bởi một số trang web
        req = urllib.request.Request(
            url, 
            data=None, 
            headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
        )
        response = urllib.request.urlopen(req)
        arr = np.asarray(bytearray(response.read()), dtype=np.uint8)
        img = cv2.imdecode(arr, -1)
        return img
    except Exception as e:
        print(f"Lỗi khi tải ảnh từ URL: {e}")
        return None

def get_random_test_image(dataset_dir="dataset/test/images"):
    if os.path.exists(dataset_dir):
        images = glob.glob(os.path.join(dataset_dir, "*.jpg")) + \
                 glob.glob(os.path.join(dataset_dir, "*.png")) + \
                 glob.glob(os.path.join(dataset_dir, "*.jpeg"))
        if images:
            return random.choice(images)
    return None

def main():
    parser = argparse.ArgumentParser(description="Test model YOLO với ảnh (local hoặc URL)")
    parser.add_argument('--model', type=str, default='AI_SelfCheckout_best.pt', help='Đường dẫn tới file model (.pt). Mặc định: AI_SelfCheckout_best.pt')
    parser.add_argument('--image', type=str, help='Đường dẫn tới file ảnh local. NẾU KHÔNG CUNG CẤP CẢ --image và --url, SẼ LẤY RANDOM TRONG TẬP TEST.')
    parser.add_argument('--url', type=str, help='Đường dẫn URL của ảnh trên mạng')
    parser.add_argument('--conf', type=float, default=0.25, help='Ngưỡng confidence score (mặc định 0.25)')
    
    args = parser.parse_args()
    
    # Load model
    try:
        model = YOLO(args.model)
        print(f"Đã load model từ {args.model}")
    except Exception as e:
        print(f"Lỗi khi load model: {e}")
        return
        
    img = None
    image_source = ""

    if args.url:
        print(f"Đang tải ảnh từ URL: {args.url}")
        img = url_to_image(args.url)
        image_source = "url"
    elif args.image:
        print(f"Đang đọc ảnh từ: {args.image}")
        if os.path.exists(args.image):
            img = cv2.imread(args.image)
            image_source = args.image
        else:
            print(f"Không tìm thấy file ảnh tại: {args.image}")
            return
    else:
        # Nếu không có args nào, random ảnh trong tập test
        print("Không có đường dẫn ảnh được cung cấp, đang lấy ngẫu nhiên 1 ảnh từ thư mục dataset/test/images...")
        test_img_path = get_random_test_image()
        if test_img_path:
            print(f"Ảnh được chọn ngẫu nhiên: {test_img_path}")
            img = cv2.imread(test_img_path)
            image_source = test_img_path
        else:
            print("Không tìm thấy ảnh nào trong thư mục dataset/test/images. Vui lòng cung cấp --image hoặc --url.")
            return
            
    if img is None:
        print("Không thể đọc được ảnh! Ảnh trống hoặc URL không hợp lệ.")
        return
        
    print("Đang dự đoán...")
    # Dự đoán
    results = model.predict(source=img, conf=args.conf, show=False)
    
    # Vẽ Bounding Box lên ảnh
    annotated_frame = results[0].plot()
    
    # Scale lại ảnh nếu quá to để tiện hiển thị trên màn hình
    height, width = annotated_frame.shape[:2]
    max_height = 800
    max_width = 1200
    if height > max_height or width > max_width:
        scaling_factor = min(max_height / float(height), max_width / float(width))
        annotated_frame = cv2.resize(annotated_frame, None, fx=scaling_factor, fy=scaling_factor, interpolation=cv2.INTER_AREA)

    # Hiển thị ảnh
    cv2.imshow("Test Image Result", annotated_frame)
    print("\n=== ĐÃ HIỂN THỊ KẾT QUẢ ===")
    print("Nhấn phím bất kỳ (ví dụ phím 'q') TRÊN CỬA SỔ ẢNH để đóng...")
    
    # Chờ phím bấm trên cửa sổ ảnh để tắt
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Lưu ảnh kết quả
    output_path = "result_test_image.jpg"
    cv2.imwrite(output_path, annotated_frame)
    print(f"Đã lưu ảnh kết quả tại {output_path}")

if __name__ == "__main__":
    main()
