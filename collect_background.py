import cv2
import os
import uuid

# Thư mục lưu ảnh Negative (Background)
# Bạn có thể upload thư mục này lên Roboflow sau khi chụp xong
SAVE_DIR = "background_images"
os.makedirs(SAVE_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)

print("=== CÔNG CỤ THU THẬP ẢNH NỀN (BACKGROUND / NEGATIVE) ===")
print("Hướng dẫn:")
print("- Đưa tay, mặt, quần áo, giỏ hàng trống... vào camera.")
print("- Nhấn phím 'c' để chụp và lưu ảnh (KHÔNG chứa sản phẩm).")
print("- Nhấn phím 'q' để thoát.")

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("Không thể kết nối camera!")
        break

    # Hiển thị số lượng ảnh đã chụp
    cv2.putText(frame, f"Da chup: {count} anh", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Collect Background", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('c'):
        # Lưu ảnh với tên ngẫu nhiên
        filename = os.path.join(SAVE_DIR, f"bg_{uuid.uuid4().hex[:8]}.jpg")
        cv2.imwrite(filename, frame)
        count += 1
        print(f"Đã lưu: {filename}")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Đã lưu tổng cộng {count} ảnh nền tại thư mục: {os.path.abspath(SAVE_DIR)}")
print("Hãy nén thư mục này thành file .zip và upload bổ sung vào project trên Roboflow của bạn!")
