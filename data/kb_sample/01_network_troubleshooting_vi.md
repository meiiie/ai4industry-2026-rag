# Sổ tay Chẩn đoán và Sửa chữa Mạng Máy tính Công nghiệp

## 1. Phân đoạn mạng VLAN và IEEE 802.1Q Trunking
Trong mạng doanh nghiệp và nhà máy, chuẩn **IEEE 802.1Q** gắn thẻ 4-byte VLAN ID vào khung Ethernet trên cổng Trunk giữa các switch.
- Lỗi **Native VLAN Mismatch**: xảy ra khi hai đầu cổng Trunk cấu hình khác Native VLAN (ví dụ đầu A là VLAN 1, đầu B là VLAN 99). Triệu chứng: CDP/LLDP liên tục cảnh báo `%CDP-4-NATIVE_VLAN_MISMATCH`, lưu lượng không gắn thẻ bị rò sang VLAN khác, và STP có thể khóa nhầm cổng. Khắc phục: đồng bộ `switchport trunk native vlan` ở cả hai đầu.
- Lỗi **Allowed VLAN list thiếu VLAN**: máy trạm thuộc VLAN 20 không ping được Default Gateway hoặc server ở switch lõi dù cùng lớp mạng, trong khi máy trong cùng switch vẫn thông. Kiểm tra bằng `show interfaces trunk`.

## 2. Chống vòng lặp chuyển mạch STP và RSTP (IEEE 802.1w)
Khi dây mạng cắm tạo vòng lặp vật lý giữa hai switch Layer 2 mà không bật STP/RSTP (hoặc tắt BPDU Guard trên cổng Access):
- Triệu chứng điển hình: **Bão quảng bá (Broadcast Storm)**, CPU switch tăng vọt gần 100%, đèn LED cổng nháy liên tục đồng loạt, bảng MAC address flapping (`%SW_MATM-4-MACFLAP_NOTIF`), mất gói toàn bộ mạng LAN.
- Cơ chế bảo vệ cổng nối máy trạm: bật `spanning-tree portfast` kết hợp `spanning-tree bpduguard enable`. Nếu có switch lạ cắm vào cổng Access và gửi gói BPDU, cổng sẽ lập tức chuyển trạng thái **err-disabled** để cô lập vòng lặp.
- Chuẩn **RSTP (IEEE 802.1w)** hội tụ nhanh hơn STP cổ điển (802.1D) từ 30-50 giây xuống còn khoảng 1-2 giây nhờ các vai trò cổng Alternate và Backup.

## 3. Định tuyến động OSPF và Chia mạng con CIDR
### 3.1 Lỗi thiết lập lân cận OSPF (Neighbor Adjacency)
Để hai router OSPF lên trạng thái **FULL**, các tham số bắt buộc phải khớp gồm: Area ID, Hello/Dead timer, Subnet Mask (trên mạng broadcast), chứng thực (Authentication), cờ Stub Area và **MTU**.
- Nếu log router báo kẹt mãi ở trạng thái **`EXSTART` / `EXCHANGE`** kèm thông báo `DBD retransmission`, nguyên nhân phổ biến nhất là **không khớp kích thước MTU (MTU mismatch)** giữa hai giao diện kết nối trực tiếp (ví dụ một đầu 1500 byte, đầu kia 1492 byte). Cách kiểm tra: `show ip interface`, xử lý bằng đồng bộ `ip mtu` hoặc tạm dùng `ip ospf mtu-ignore`.
- Nếu kẹt ở trạng thái **`INIT`**: chỉ một phía nhận được gói Hello (lỗi ACL chặn địa chỉ multicast `224.0.0.5` hoặc lỗi cáp một chiều).

### 3.2 Quy tắc chia mạng con (Subnetting / CIDR)
| Prefix CIDR | Subnet Mask | Số địa chỉ IP tổng | Số host khả dụng | Bước nhảy (Block size) |
| --- | --- | --- | --- | --- |
| `/24` | `255.255.255.0` | 256 | 254 | 1 ở octet 3 |
| `/25` | `255.255.255.128` | 128 | 126 | 128 ở octet 4 |
| `/26` | `255.255.255.192` | 64 | 62 | 64 ở octet 4 |
| `/27` | `255.255.255.224` | 32 | 30 | 32 ở octet 4 |
| `/28` | `255.255.255.240` | 16 | 14 | 16 ở octet 4 |
| `/30` | `255.255.255.252` | 4 | 2 | 4 ở octet 4 |

Ví dụ: Mạng `192.168.10.0/26` có Subnet Mask `255.255.255.192`, dải host khả dụng từ `192.168.10.1` đến `192.168.10.62`, và địa chỉ Broadcast là `192.168.10.63`. Nếu gán IP `192.168.10.65/26` cho thiết bị cần giao tiếp trực tiếp với gateway `192.168.10.1/26`, thiết bị sẽ thuộc subnet khác (`192.168.10.64/26`) và không thể tới được gateway.

## 4. Chẩn đoán sự cố Lớp 3, DHCP, ARP và DNS
- **Trùng địa chỉ IP (Duplicate IP / IP Conflict)**: kết nối chập chờn, lúc ping được lúc mất. Khi kiểm tra bảng ARP (`arp -a`), cùng một địa chỉ IP liên tục đổi sang hai địa chỉ MAC khác nhau. Nguyên nhân thường do gán IP tĩnh nằm trong dải cấp phát (pool) của DHCP Server mà chưa loại trừ (`ip dhcp excluded-address`).
- **Máy trạm nhận địa chỉ APIPA (`169.254.x.x/16`)**: máy trạm không liên lạc được với DHCP Server (dịch vụ DHCP sập, thiếu `ip helper-address` trên router giữa các VLAN khác nhau, hoặc hết pool địa chỉ IP).
- **Ping được `8.8.8.8` nhưng không mở được tên miền web**: lớp mạng và định tuyến ra Internet bình thường, lỗi nằm ở **phân giải tên miền DNS** (sai DNS server hoặc tường lửa chặn cổng `UDP/53` / `TCP/53`).
