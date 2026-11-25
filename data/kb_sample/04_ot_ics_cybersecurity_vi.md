# Cẩm nang An toàn Thông tin Công nghiệp (OT / ICS Cybersecurity — IEC 62443 & NIST SP 800-82)

## 1. Mô hình Tham chiếu Purdue (Purdue Reference Model) và Phân vùng IDMZ
Theo **NIST SP 800-82 Rev.3** và chuẩn **ISA/IEC 62443**, mạng nhà máy phải tách biệt nghiêm ngặt giữa khối IT (Enterprise) và khối OT (Industrial Control):
- **Level 0 (Physical Process)**: Cảm biến (`4-20mA`, RTD), cơ cấu chấp hành, van, biến tần.
- **Level 1 (Basic Control)**: Bộ điều khiển **PLC**, RTU, IED thực thi vòng điều khiển thời gian thực.
- **Level 2 (Area Supervisory Control)**: Trạm **SCADA**, HMI, Engineering Workstation (EWS) giám sát khu vực sản xuất.
- **Level 3 (Site Operations)**: Historian, MES, máy chủ quản lý bản vá/domain nội bộ OT.
- **Level 3.5 (Industrial DMZ - IDMZ)**: Vùng đệm trung gian **bắt buộc** giữa IT (Level 4/5) và OT (Level 0-3). Mọi luồng dữ liệu IT <-> OT (như đẩy dữ liệu Historian lên ERP) phải kết thúc phiên (protocol break) tại IDMZ; **tuyệt đối không cho phép kết nối trực tiếp từ Level 4/5 xuống PLC ở Level 1**.
- **Level 4-5 (Enterprise IT)**: ERP, email, mạng văn phòng, kết nối Internet.

## 2. Nguyên tắc Khác biệt giữa IT và OT Security (AIC vs CIA)
Trong hệ thống CNTT văn phòng (IT), thứ tự ưu tiên thường là **C-I-A** (Confidentiality -> Integrity -> Availability). Ngược lại, trong hệ thống điều khiển công nghiệp (OT/ICS), thứ tự ưu tiên an toàn tính mạng và dây chuyền là **A-I-C** (**Availability - Tính sẵn sàng** -> **Integrity - Tính toàn vẹn** -> **Confidentiality - Tính bí mật**).
- **Cảnh báo quét lỗ hổng chủ động (Active Scanning)**: Không chạy quét cổng mạnh (`nmap -A`, Nessus active exploit) trực tiếp trên mạng PLC thời gian thực vì bộ nhớ stack TCP/IP của PLC cũ rất nhỏ, dễ bị **treo CPU PLC** và dừng dây chuyền sản xuất. Thay vào đó dùng **giám sát thụ động (Passive Network Monitoring)** qua cổng SPAN/Mirror hoặc Network TAP.

## 3. Phân vùng Zones & Conduits (IEC 62443) và Cổng một chiều (Data Diode)
- **Zone (Vùng bảo mật)**: Nhóm tài sản có cùng yêu cầu mức độ bảo mật (Security Level `SL-1` đến `SL-4`).
- **Conduit (Kênh dẫn)**: Đường truyền thông kiểm soát luồng dữ liệu giữa các Zone, áp dụng tường lửa công nghiệp **DPI (Deep Packet Inspection)** hiểu giao thức Modbus/S7comm/OPC UA.
- **Data Diode (Unidirectional Security Gateway)**: Thiết bị phần cứng quang học chỉ cho phép tín hiệu truyền **một chiều vật lý** (ví dụ từ Historian OT ra mạng IT để báo cáo), ngăn chặn tuyệt đối mọi gói tin tấn công quay ngược từ IT vào OT.
- **Tấn công giao thức Modbus/TCP không xác thực**: Giao thức Modbus/TCP nguyên bản (cổng `TCP/502`) **không có mã hóa và không có cơ chế xác thực** (cleartext). Kẻ tấn công nằm trong cùng VLAN có thể gửi lệnh ghi giả mạo **Function Code `0x05` (Write Single Coil)** hoặc **`0x06` / `0x10` (Write Single/Multiple Registers)** để thay đổi setpoint nguy hiểm. Phòng vệ: phân đoạn VLAN + tường lửa DPI chỉ cho phép máy chủ SCADA hợp lệ gửi lệnh ghi (allowlist IP + Function Code), hoặc nâng cấp **Modbus/TCP Security (TLS trên cổng `TCP/802`)**.

## 4. Nhận diện Mã độc ICS Kinh điển & Ứng cứu Sự cố OT
| Mã độc ICS | Mục tiêu & Cơ chế tấn công đặc trưng | Dấu hiệu / Biện pháp phòng ngừa trọng tâm |
| --- | --- | --- |
| **Stuxnet** | Nhắm vào PLC Siemens S7-300/S7-400 qua phần mềm Step7, lây lan bằng USB (lỗ hổng `.LNK`), chỉnh tốc độ biến tần máy ly tâm trong khi gửi dữ liệu giả lên HMI (man-in-the-middle nội bộ). | Khóa cổng USB vật lý/kiểm soát kiosk quét USB trước khi đưa vào EWS; giám sát thay đổi logic PLC. |
| **TRITON / TRISIS** | Nhắm trực tiếp vào bộ điều khiển hệ thống an toàn **SIS (Safety Instrumented System — Triconex)** để vô hiệu hóa cơ chế ngắt khẩn cấp. | Chuyển khóa vật lý của bộ SIS sang chế độ **`RUN`** (không để ở `PROGRAM`/`REMOTE`) trong lúc vận hành bình thường. |
| **Industroyer / Industroyer2** | Nhắm vào trạm biến áp điện, nói trực tiếp các giao thức lưới điện **IEC 60870-5-104 (`TCP/2404`)**, **IEC 61850**, **DNP3** để đóng/cắt máy cắt (circuit breaker) liên tục gây mất điện diện rộng. | Giám sát IDS thụ động phát hiện bất thường lệnh điều khiển IEC-104/DNP3, cô lập trạm điều khiển khỏi mạng IT. |
