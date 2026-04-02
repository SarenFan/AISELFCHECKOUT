import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

# 1. CẤU HÌNH TRANG WEB
st.set_page_config(page_title="AI Self-Checkout", page_icon="🛒", layout="wide")

# 2. LOAD CÁC MÔ HÌNH (Sử dụng Cache để tối ưu)
@st.cache_resource
def load_models():
    try:
        model_products = YOLO('fast.pt')
    except Exception as e:
        st.error(f"Lỗi load model sản phẩm: {e}")
        st.stop()
        
    try:
        model_hands = YOLO('hand_best.pt')
    except Exception as e:
        st.error(f"Lỗi load model bàn tay: {e}. Đảm bảo bạn đã có file hand_best.pt")
        st.stop()
        
    try:
        model_person = YOLO('yolov8n.pt') # Model siêu nhẹ mặc định của YOLO để nhận diện Người (Person)
    except Exception as e:
        st.error(f"Lỗi load model người: {e}")
        st.stop()
        
    return model_products, model_hands, model_person

model_products, model_hands, model_person = load_models()

# 3. CƠ SỞ DỮ LIỆU GIÁ
price_database = {
    "Tomato": 25000, "Cucumber": 18000, "Lime": 40000,
    "Carrot": 22000, "Banana": 30000, "Cabbage": 15000,
    "Chilli": 80000, "Potato": 20000, "Garlic": 60000,
    "Pineapple": 25000, "Egg": 3500, "apple": 55000, "vegetable": 12000
}

# Hàm phụ: Kiểm tra xem 2 hộp (box) có giao nhau không
def check_overlap(box1, box2):
    # box format: [x1, y1, x2, y2]
    # Trả về True nếu 2 box có đè lên nhau
    if box1[0] > box2[2] or box2[0] > box1[2]:
        return False
    if box1[1] > box2[3] or box2[1] > box1[3]:
        return False
    return True

# 4. GIAO DIỆN CHÍNH
st.title("🛒 Hệ Thống Siêu Thị AI Self-Checkout")
st.markdown("---")

col_camera, col_bill = st.columns([6, 4])

with col_camera:
    st.header("📸 Máy Quét Sản Phẩm")
    st.info("Đưa các mặt hàng của bạn vào camera và nhấn nút chụp.")
    camera_image = st.camera_input("Camera")

with col_bill:
    st.header("🧾 Hóa Đơn Thanh Toán")
    
    if camera_image is not None:
        with st.spinner('Trí tuệ nhân tạo đang xử lý...'):
            img = Image.open(camera_image)
            img_array = np.array(img)
            
            # --- CHUYỂN HỆ MÀU RGB (PIL) SANG BGR CHO YOLO ---
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # --- CHẠY CẢ 3 MODEL SONG SONG VỚI CÁC THÔNG SỐ TỐI ƯU ---
            results_hands = model_hands.predict(source=img_bgr, conf=0.3, verbose=False)
            results_person = model_person.predict(source=img_bgr, conf=0.4, classes=[0], verbose=False) # Lọc riêng class 0 (Person/Người)
            
            results_products = model_products.predict(
                source=img_bgr, 
                conf=0.45,          # ĐÃ TĂNG NGƯỠNG LÊN 45% NHƯ YÊU CẦU ĐỂ DIỆT RÁC
                imgsz=800,          # (Tối ưu) Phóng to ảnh để nhìn rõ các sản phẩm nhỏ (Garlic, Chilli)
                iou=0.45,           # (Tối ưu) Gộp các box trùng nhau, tránh tính 1 món 2 lần
                agnostic_nms=True,  # (Tối ưu) Chống chồng chéo 2 nhãn khác nhau lên 1 vật
                augment=True,       # (Tối ưu) TTA - Lật/Thu phóng ảnh để tăng độ chính xác
                verbose=False
            )
            
            # --- THU THẬP TỌA ĐỘ VÙNG CẤM (BÀN TAY & NGƯỜI) ---
            hands_boxes = [box.xyxy[0].cpu().numpy() for box in results_hands[0].boxes]
            person_boxes = [box.xyxy[0].cpu().numpy() for box in results_person[0].boxes]
            
            total_bill = 0
            sure_items = []
            unsure_items = False
            hand_held_count = 0
            person_overlap_count = 0
            
            valid_boxes = []

            for box in results_products[0].boxes:
                cls_id = int(box.cls[0])
                name = model_products.names[cls_id]
                confidence = float(box.conf[0])
                product_coords_xyxy = box.xyxy[0].cpu().numpy()
                
                # --- LOGIC LOẠI TRỪ (MẶT NGƯỜI HOẶC BÀN TAY) ---
                overlapped_with_hand = False
                for hand_box in hands_boxes:
                    if check_overlap(product_coords_xyxy, hand_box):
                        overlapped_with_hand = True
                        break
                
                overlapped_with_person = False
                for person_box in person_boxes:
                    if check_overlap(product_coords_xyxy, person_box):
                        overlapped_with_person = True
                        break
                
                if overlapped_with_hand:
                    hand_held_count += 1
                    continue # Bỏ qua vì đang cầm trên tay
                elif overlapped_with_person:
                    person_overlap_count += 1
                    continue # Bỏ qua vì diện mạo giống hoặc nằm trên người (vd áo quả táo / mặt người)
                
                # Lưu lại hộp hợp lệ để vẽ
                valid_boxes.append((product_coords_xyxy, name, confidence))
                
                # Tính tiền bình thường cho củ quả "sạch"
                if confidence >= 0.4:
                    sure_items.append((name, confidence))
                    if name in price_database:
                        total_bill += price_database[name]
                else:
                    unsure_items = True

            # GIAO DIỆN HÓA ĐƠN
            if len(sure_items) == 0:
                if hand_held_count > 0:
                    st.warning("🤚 Vui lòng đặt sản phẩm xuống bàn, hệ thống không tính tiền khi bạn đang cầm sản phẩm trên tay!")
                else:
                    st.warning("Giỏ hàng trống hoặc hệ thống chưa nhìn rõ sản phẩm.")
            else:
                st.success("Nhận diện thành công!")
                
                if hand_held_count > 0:
                    st.toast("Đã bỏ qua các sản phẩm đang cầm trên tay.", icon="🤚")
                if person_overlap_count > 0:
                    st.toast("Đã bỏ qua một số khu vực bị nhận diện nhầm trên người.", icon="👤")
                
                for item, conf in sure_items:
                    price = price_database.get(item, 0)
                    st.write(f"🥦 **{item}** \n👉 **{price:,} đ**")
                
                st.markdown("---")
                st.markdown(f"### 💰 TỔNG CỘNG: {total_bill:,} VNĐ")
                
                if unsure_items:
                    st.warning("⚠️ **Hệ thống nghi ngờ có sản phẩm bị che khuất!**\nVui lòng tách rời các món hàng không để chồng lên nhau và quét lại.")
                else:
                    st.info(f"❓ Máy đếm được **{len(sure_items)}** món. Vui lòng đối chiếu với thực tế.")
                    if st.button("💳 Tiến hành Thanh Toán", use_container_width=True):
                        st.balloons()
                        st.success("Thanh toán thành công! Cảm ơn quý khách.")

        # Hiển thị ảnh
        with col_camera:
            st.markdown("### Kết quả AI góc nhìn trực quan:")
            
            # Khởi tạo ảnh vẽ
            img_with_product_boxes = img_bgr.copy()
            
            # Chỉ vẽ các hộp hợp lệ (không bị đè bởi người/tay) lên ảnh bằng OpenCV
            for coords, name, conf in valid_boxes:
                x1, y1, x2, y2 = map(int, coords)
                color = (0, 204, 255) # Màu vàng cam (BGR)
                
                # Vẽ khung
                cv2.rectangle(img_with_product_boxes, (x1, y1), (x2, y2), color, 2)
                
                # Chuẩn bị Nhãn
                label = f"{name}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                
                # Vẽ nền cho chữ
                cv2.rectangle(img_with_product_boxes, (x1, y1 - 25), (x1 + w, y1), color, -1)
                
                # Viết chữ
                cv2.putText(img_with_product_boxes, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            st.image(cv2.cvtColor(img_with_product_boxes, cv2.COLOR_BGR2RGB), use_container_width=True)
    else:
        st.write("Vui lòng chụp ảnh để bắt đầu tính tiền.")