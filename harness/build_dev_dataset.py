"""Generate realistic Vietnamese Industrial Troubleshooting KB (PDF + Markdown) & 24-MCQ Dev Benchmark.

Covers all 4 competition pillars from AI4Industry Challenge 2026 Article 1:
1. Network Troubleshooting (VLAN, STP/RSTP, OSPF, Subnet/CIDR, ARP/DHCP/NAT)
2. PLC / SCADA / Industrial Protocols (REAL multi-page Unicode PDF with tables for live OCRia-nano-1 testing!)
3. Computer Hardware & OS Repair (POST, RAM/ECC, SMART/RAID, BSOD hex codes, Linux dmesg/OOM)
4. Industrial Cybersecurity (Purdue Model, IEC 62443, NIST SP 800-82, OT firewalls, ICS malware)
"""

from __future__ import annotations

import json
from pathlib import Path

KB_NETWORK_MD = """# Sổ tay Chẩn đoán và Sửa chữa Mạng Máy tính Công nghiệp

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
"""

KB_HARDWARE_MD = """# Sổ tay Sửa chữa Phần cứng Máy tính và Hệ điều hành Công nghiệp

## 1. Khởi động POST, Mã tiếng bíp BIOS và Lỗi Nguồn
Khi bật nguồn máy tính công nghiệp (IPC) hoặc máy chủ, quy trình **POST (Power-On Self-Test)** kiểm tra CPU, RAM, VGA trước khi nạp hệ điều hành:
- **Quạt nguồn quay rồi tắt ngay sau 1-2 giây (Boot loop phần cứng)**: kiểm tra chập mạch đường nguồn 12V/5V, cáp nguồn phụ CPU 4/8-pin chưa cắm, hoặc bộ nguồn (PSU) sụt áp.
- **Không lên hình kèm tiếng bíp lặp lại (ví dụ 3 tiếng bíp dài/liên tiếp trên AMI/Award BIOS)**: lỗi **RAM chưa nhận / chân DIMM oxy hóa / thanh RAM hỏng**. Bước xử lý đầu tiên chuẩn mực là tháo nguồn, vệ sinh chân tiếp xúc RAM, thử cắm từng thanh vào từng khe DIMM.
- **Lỗi đồng hồ hệ thống reset về năm cũ kèm thông báo `CMOS Checksum Bad` / `Press F1 to Run Setup`**: hết pin CMOS (`CR2032` điện áp dưới 2.7V). Thay pin `CR2032` mới và cấu hình lại BIOS.

## 2. Chẩn đoán Lỗi Bộ nhớ (RAM), Ổ cứng (SMART/RAID) và Quá nhiệt
- **RAM ECC trên máy chủ công nghiệp**: phát hiện và tự sửa lỗi đơn bit (Single-Bit Error - SBE), phát hiện nhưng không sửa được lỗi đa bit (Multi-Bit Error - MBE / Uncorrectable ECC -> gây Kernel Panic hoặc Machine Check Exception). Nếu log `edac-util` hoặc iDRAC/iLO báo SBE tăng đột biến trên cùng một khe `DIMM_A2`, cần lên lịch thay thanh RAM tại khe đó trước khi xảy ra MBE.
- **Ổ cứng SSD/HDD & S.M.A.R.T.**: các chỉ số cảnh báo sắp hỏng nghiêm trọng gồm `Reallocated_Sector_Ct` (ID 5), `Current_Pending_Sector` (ID 197), `Offline_Uncorrectable` (ID 198) tăng nhanh.
- **Mảng RAID**:
  - **RAID 0** (Striping): tăng tốc độ nhưng chịu lỗi 0 ổ; hỏng 1 ổ là mất toàn bộ dữ liệu.
  - **RAID 1** (Mirroring): chịu lỗi tối đa 1 ổ trong cặp 2 ổ.
  - **RAID 5** (Striping with single parity): yêu cầu tối thiểu 3 ổ, chịu lỗi tối đa **1 ổ**; nếu 1 ổ lỗi mảng chuyển trạng thái `Degraded` (vẫn đọc/ghi chậm), hỏng thêm ổ thứ 2 trong lúc rebuild sẽ mất sạch dữ liệu.
  - **RAID 6** (Dual parity): tối thiểu 4 ổ, chịu lỗi đồng thời **2 ổ**.
- **Quá nhiệt (Thermal Throttling)**: CPU tự hạ xung mạnh khi nhiệt độ chạm ngưỡng TjMax (~95-100°C), gây giật lag đột ngột hoặc sập nguồn đột ngột khi tải nặng. Kiểm tra keo tản nhiệt khô, quạt tản nhiệt kẹt bụi, hoặc cảm biến nhiệt độ.

## 3. Bảng Mã lỗi Windows BSOD và Sự cố Hệ điều hành Linux
| Mã lỗi / Thông điệp | Hệ điều hành | Nguyên nhân gốc điển hình | Cách xử lý ưu tiên |
| --- | --- | --- | --- |
| `0x0000007B` (`INACCESSIBLE_BOOT_DEVICE`) | Windows | Sai chế độ bộ điều khiển ổ đĩa trong BIOS (`AHCI` vs `RAID/IDE`) hoặc thiếu driver lưu trữ sau khi cập nhật/ghost. | Kiểm tra chế độ SATA/NVMe trong BIOS, vào WinRE chạy `bootrec` / khôi phục driver lưu trữ. |
| `0x0000001A` (`MEMORY_MANAGEMENT`) | Windows | Thanh RAM lỗi vật lý, XMP không ổn định hoặc lỗi pagefile/driver bộ nhớ. | Chạy `MemTest86` / Windows Memory Diagnostic, tắt ép xung RAM, kiểm tra từng thanh DIMM. |
| `0x000000EF` (`CRITICAL_PROCESS_DIED`) | Windows | Tệp hệ thống lõi bị hỏng hoặc tiến trình `csrss.exe`/`wininit.exe` bị chấm dứt bất thường. | Boot Safe Mode/WinRE chạy `sfc /scannow` và `DISM /Online /Cleanup-Image /RestoreHealth`. |
| `0x80070005` (`E_ACCESSDENIED`) | Windows | Thiếu quyền truy cập NTFS/Registry hoặc tiến trình dịch vụ bị phần mềm bảo mật chặn. | Kiểm tra ACL thư mục, quyền Administrator/SYSTEM của service. |
| `Out of memory: Killed process ... (oom-killer)` | Linux (`dmesg`) | Tiến trình rò rỉ bộ nhớ (memory leak) làm cạn RAM vật lý + Swap khiến nhân Linux kích hoạt OOM-Killer giết tiến trình có `oom_score` cao nhất. | Phân tích tiến trình rò rỉ bộ nhớ, giới hạn `MemoryMax` trong `systemd`/cgroup, tăng RAM/Swap. |
| `No space left on device` (dù `df -h` còn dung lượng trống) | Linux | **Cạn kiệt Inode** (`df -i` báo 100% IUse%) do hàng triệu file log/session nhỏ chưa dọn dẹp. | Tìm thư mục chứa nhiều file nhỏ (`find`), xóa bớt file rác/log và cấu hình `logrotate`. |
"""

KB_OT_SECURITY_MD = """# Cẩm nang An toàn Thông tin Công nghiệp (OT / ICS Cybersecurity — IEC 62443 & NIST SP 800-82)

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
"""


def _find_unicode_font() -> tuple[str, str]:
    """Find a Windows/Linux TTF font with full Vietnamese diacritics support."""
    candidates = [
        ("ArialVN", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
        ("SegoeUIVN", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
        ("DejaVuVN", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for name, reg, bold in candidates:
        if Path(reg).exists():
            return name, reg
    return "Helvetica", ""


def generate_plc_scada_pdf(out_pdf: Path) -> None:
    """Create a real multi-page Vietnamese+English PLC/SCADA manual PDF with complex tables."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    font_name, font_path = _find_unicode_font()
    if font_path:
        pdfmetrics.registerFont(TTFont(font_name, font_path))
        bold_path = font_path.replace("arial.ttf", "arialbd.ttf").replace("segoeui.ttf", "segoeuib.ttf")
        if Path(bold_path).exists() and bold_path != font_path:
            pdfmetrics.registerFont(TTFont(f"{font_name}-Bold", bold_path))
            bold_name = f"{font_name}-Bold"
        else:
            bold_name = font_name
    else:
        bold_name = "Helvetica-Bold"

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1VN", parent=styles["Heading1"], fontName=bold_name, fontSize=15, spaceAfter=8)
    h2 = ParagraphStyle("H2VN", parent=styles["Heading2"], fontName=bold_name, fontSize=12, spaceBefore=10, spaceAfter=6)
    body = ParagraphStyle("BodyVN", parent=styles["Normal"], fontName=font_name, fontSize=10, leading=14, spaceAfter=6)
    cell = ParagraphStyle("CellVN", parent=styles["Normal"], fontName=font_name, fontSize=8.5, leading=11)

    def make_table(rows: list[list[str]], col_widths: list[int]) -> Table:
        wrapped = [[Paragraph(c, cell) for c in r] for r in rows]
        tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        return tbl

    story = [
        Paragraph("Tài liệu Kỹ thuật: Chẩn đoán Sự cố PLC, SCADA và Truyền thông Công nghiệp", h1),
        Paragraph(
            "Tài liệu này hướng dẫn quy trình chẩn đoán lỗi theo 4 lớp (Vật lý - Mạng - Giao thức - SCADA) "
            "cho hệ thống PLC Siemens S7-1200/S7-1500, truyền thông Modbus RTU (RS-485), Modbus/TCP, PROFINET và OPC UA.",
            body,
        ),
        Paragraph("1. Bảng mã trạng thái đèn LED chẩn đoán PLC Siemens S7-1200 / S7-1500", h2),
        make_table(
            [
                ["Đèn LED / Trạng thái", "Ý nghĩa kỹ thuật", "Nguyên nhân phổ biến & Bước xử lý"],
                [
                    "RUN/STOP sáng cam cố định",
                    "CPU ở trạng thái STOP (không chạy chương trình điều khiển)",
                    "Chuyển chế độ trong TIA Portal sang RUN; kiểm tra Diagnostic Buffer xem lỗi OB chưa nạp hoặc lỗi vòng quét (Watchdog timeout).",
                ],
                [
                    "ERROR / SF LED nhấp nháy đỏ",
                    "System Fault — lỗi phần cứng nội bộ, lỗi lập trình hoặc lỗi cấu hình I/O",
                    "Kết nối TIA Portal đọc Diagnostic Buffer; kiểm tra module mở rộng lỏng rắc, sai địa chỉ I/O hoặc chia cho 0.",
                ],
                [
                    "BF LED nhấp nháy đỏ",
                    "Bus Fault — mất kết nối mạng truyền thông PROFIBUS / PROFINET tới Remote I/O",
                    "Kiểm tra cáp Ethernet/PROFIBUS, đầu nối RJ-45, nguồn 24VDC của trạm Remote I/O và tên thiết bị PROFINET Device Name.",
                ],
                [
                    "MAINT sáng vàng",
                    "Maintenance demanded — cảnh báo bảo trì hệ thống",
                    "Cảnh báo suy hao quang, pin dự phòng yếu, hoặc cần cập nhật firmware/thay thế thiết bị dự phòng.",
                ],
            ],
            [115, 145, 250],
        ),
        Spacer(1, 10),
        Paragraph("2. Bảng mã ngoại lệ (Exception Codes) giao thức Modbus RTU & Modbus/TCP", h2),
        Paragraph(
            "Khi PLC/Slave nhận được khung truyền hợp lệ nhưng không thể thực thi lệnh, Slave trả về mã hàm cộng 0x80 kèm Exception Code:",
            body,
        ),
        make_table(
            [
                ["Mã Exception", "Tên chuẩn Modbus", "Nguyên nhân gốc & Cách khắc phục"],
                [
                    "0x01 (01)",
                    "Illegal Function",
                    "Slave không hỗ trợ mã hàm (Function Code) yêu cầu (ví dụ gửi FC16 tới thiết bị chỉ hỗ trợ FC03/FC06).",
                ],
                [
                    "0x02 (02)",
                    "Illegal Data Address",
                    "Địa chỉ thanh ghi (Register Address) vượt ngoài phạm vi hoặc sai lệch offset 0-based vs 1-based (40001 vs 0).",
                ],
                [
                    "0x03 (03)",
                    "Illegal Data Value",
                    "Giá trị ghi vào thanh ghi vượt giới hạn cho phép hoặc số lượng thanh ghi đọc/ghi vượt chuẩn (tối đa 125 holding registers).",
                ],
                [
                    "0x04 (04)",
                    "Slave Device Failure",
                    "Lỗi nội bộ không thể phục hồi bên trong thiết bị Slave khi đang xử lý yêu cầu.",
                ],
                [
                    "0x0B (11)",
                    "Gateway Target Device Failed to Respond",
                    "Modbus TCP-to-RTU Gateway không nhận được phản hồi từ Slave RS-485 phía sau (sai Slave ID, đứt dây RS-485, sai baudrate).",
                ],
            ],
            [80, 145, 285],
        ),
        Spacer(1, 10),
        Paragraph("3. Bảng Cổng Giao thức Công nghiệp (OT Protocol Port Matrix)", h2),
        make_table(
            [
                ["Giao thức", "Cổng mặc định", "Triệu chứng khi tường lửa chặn cổng"],
                [
                    "Modbus/TCP",
                    "TCP/502",
                    "SCADA vẫn ping ICMP được PLC nhưng toàn bộ tag báo Comm Fail / Bad Quality / Connection Refused.",
                ],
                [
                    "Siemens S7comm / ISO-TSAP",
                    "TCP/102",
                    "TIA Portal hoặc driver SCADA Siemens ping thấy PLC nhưng không online/đọc được khối dữ liệu DB.",
                ],
                [
                    "OPC UA",
                    "TCP/4840",
                    "Client OPC UA không duyệt được Endpoint hoặc báo lỗi Timeout / BadCommunicationError; cần kiểm tra thêm chứng chỉ X.509.",
                ],
                [
                    "IEC 60870-5-104",
                    "TCP/2404",
                    "Mất giám sát trạm biến áp RTU/IED trên SCADA điện lực.",
                ],
                [
                    "DNP3",
                    "TCP/20000",
                    "Mất polling dữ liệu đo lường từ thiết bị trường RTU qua mạng WAN/TCP.",
                ],
            ],
            [125, 95, 290],
        ),
        Spacer(1, 10),
        Paragraph("4. Xử lý sự cố Vật lý RS-485, Tín hiệu Analog 4-20mA và Nguồn 24VDC", h2),
        Paragraph(
            "- Bus truyền thông nối tiếp RS-485 (Modbus RTU) yêu cầu đấu nối kiểu daisy-chain (mạch nối tiếp, tránh hình sao), "
            "cáp xoắn đôi có bọc chống nhiễu (shielded twisted pair, nối đất lớp chống nhiễu tại ĐÚNG 1 ĐẦU để tránh dòng vòng đất ground loop), "
            "và bắt buộc gắn điện trở đầu cuối (terminating resistor) giá trị 120 Ohm ở hai đầu xa nhất của tuyến bus để triệt tiêu phản xạ tín hiệu (signal reflection) ở tốc độ cao hoặc dây dài trên 100m. "
            "Nếu đảo cực tính dây D+ (A) và D- (B), toàn bộ khung truyền bị sai CRC và không nhận được dữ liệu.",
            body,
        ),
        Paragraph(
            "- Vòng dòng công nghiệp 4-20mA (Analog Current Loop): ưu điểm lớn hơn 0-10V là ít suy hao trên đường dây dài và phát hiện đứt dây tức thì. "
            "Giá trị 4mA tương ứng 0% dải đo (live zero), 20mA tương ứng 100%. Nếu kênh Analog Input đọc về 0mA (dưới 3.6mA theo chuẩn NAMUR NE43), "
            "kết luận ngay đứt dây cảm biến, mất nguồn vòng 24VDC hoặc cảm biến hỏng (open circuit). Nếu nguồn 24VDC bị sụt áp xuống dưới 19.2VDC, "
            "PLC có thể khởi động lại liên tục (brownout) hoặc rớt mô-đun Remote I/O.",
            body,
        ),
        Paragraph(
            "- Tốc độ quét (Polling Rate) & Bộ đệm SCADA: nếu SCADA vẫn ping được PLC nhưng giá trị tag cập nhật rất chậm (stale data) hoặc ngắt quãng timeout, "
            "kiểm tra chu kỳ polling quá dày gây tràn bộ đệm truyền thông của CPU PLC, sai số Rack/Slot trong cấu hình driver (ví dụ S7-1200 luôn là Rack 0, Slot 1; S7-300 thường là Rack 0, Slot 2), "
            "hoặc ổ đĩa máy chủ SCADA đầy 100% do log lịch sử Historian không được dọn.",
            body,
        ),
    ]

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out_pdf), pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    doc.build(story)


DEV_BENCHMARK_QUESTIONS = [
    # --- 1. Network Troubleshooting (6 questions) ---
    {
        "id": "NET-01",
        "category": "network",
        "source_doc": "01_network_troubleshooting_vi",
        "question": "Hai router OSPF kết nối trực tiếp qua đường cáp quang nhưng trạng thái lân cận liên tục kẹt ở EXSTART/EXCHANGE và log ghi nhận DBD retransmission. Nguyên nhân gốc phổ biến nhất là gì?",
        "options": {
            "A": "Sai mật khẩu chứng thực MD5 giữa hai router",
            "B": "Không khớp kích thước MTU (MTU mismatch) giữa hai giao diện kết nối trực tiếp",
            "C": "ACL chặn gói tin multicast 224.0.0.5 theo một chiều",
            "D": "Cả hai router đang cấu hình khác Area ID"
        },
        "answer": "B"
    },
    {
        "id": "NET-02",
        "category": "network",
        "source_doc": "01_network_troubleshooting_vi",
        "question": "Một máy trạm mới cắm vào switch tầng 2 không truy cập được mạng, địa chỉ IP nhận được là 169.254.48.12/16. Nguyên nhân nào phù hợp nhất?",
        "options": {
            "A": "Máy trạm bị trùng địa chỉ IP tĩnh với Default Gateway",
            "B": "Cổng switch bị cấu hình sai Native VLAN trên đường Trunk",
            "C": "Máy trạm không liên lạc được với DHCP Server (APIPA fallback) do thiếu ip helper-address hoặc DHCP sập/hết pool",
            "D": "Tường lửa đang chặn cổng UDP/53 khiến DNS không phân giải được"
        },
        "answer": "C"
    },
    {
        "id": "NET-03",
        "category": "network",
        "source_doc": "01_network_troubleshooting_vi",
        "question": "Mạng con của xưởng sản xuất được quy hoạch là 192.168.10.0/26 với Default Gateway 192.168.10.1. Kỹ thuật viên gán IP tĩnh 192.168.10.65/26 cho máy tính giám sát thì không ping được gateway. Lý do là gì?",
        "options": {
            "A": "192.168.10.65 là địa chỉ Broadcast của mạng 192.168.10.0/26",
            "B": "Mạng 192.168.10.0/26 chỉ có dải host từ 192.168.10.1 đến 192.168.10.62 nên 192.168.10.65 thuộc subnet khác (192.168.10.64/26)",
            "C": "Subnet mask /26 tương ứng 255.255.255.224 chỉ hỗ trợ tối đa 30 host",
            "D": "Gateway bắt buộc phải là địa chỉ cuối cùng 192.168.10.62"
        },
        "answer": "B"
    },
    {
        "id": "NET-04",
        "category": "network",
        "source_doc": "01_network_troubleshooting_vi",
        "question": "Mạng LAN nhà xưởng đột ngột nghẽn nặng, CPU switch tăng lên gần 100%, đèn LED các cổng nháy đồng loạt và syslog ghi nhận %SW_MATM-4-MACFLAP_NOTIF. Tính năng nào nên bật trên cổng Access để tự động đưa cổng về err-disabled khi có switch lạ cắm vào gây vòng lặp?",
        "options": {
            "A": "ip ospf mtu-ignore",
            "B": "spanning-tree bpduguard enable kết hợp portfast",
            "C": "ip dhcp excluded-address",
            "D": "switchport trunk native vlan 99"
        },
        "answer": "B"
    },
    {
        "id": "NET-05",
        "category": "network",
        "source_doc": "01_network_troubleshooting_vi",
        "question": "Kỹ sư mạng chạy lệnh ping 8.8.8.8 thành công với độ trễ 12ms nhưng trình duyệt không mở được bất kỳ trang web nào bằng tên miền. Cần kiểm tra thành phần nào đầu tiên?",
        "options": {
            "A": "Cáp quang đường uplink và cấu hình Native VLAN",
            "B": "Bảng định tuyến OSPF và thông số MTU",
            "C": "Cấu hình DNS Server và quy tắc tường lửa cho cổng UDP/53, TCP/53",
            "D": "Địa chỉ MAC trùng lặp trong bảng ARP"
        },
        "answer": "C"
    },
    {
        "id": "NET-06",
        "category": "network",
        "source_doc": "01_network_troubleshooting_vi",
        "question": "Log trên switch phân phối liên tục xuất hiện thông báo %CDP-4-NATIVE_VLAN_MISMATCH giữa hai switch đấu nối Trunk chuẩn IEEE 802.1Q. Cách khắc phục chuẩn xác là gì?",
        "options": {
            "A": "Đồng bộ cấu hình switchport trunk native vlan giống nhau ở cả hai đầu cổng Trunk",
            "B": "Tắt giao thức RSTP (IEEE 802.1w) trên cả hai switch",
            "C": "Chuyển cổng Trunk sang chế độ Access VLAN 1",
            "D": "Tăng giá trị Hello/Dead timer của giao thức CDP"
        },
        "answer": "A"
    },
    # --- 2. PLC / SCADA / Industrial Protocols (6 questions grounded in OCRia-nano-1 PDF!) ---
    {
        "id": "PLC-01",
        "category": "plc_scada",
        "source_doc": "02_plc_scada_modbus_guide",
        "question": "Trạm SCADA vẫn ping ICMP thành công tới PLC tại 192.168.10.25 nhưng toàn bộ tag Modbus/TCP báo Comm Fail / Bad Quality. Cổng tường lửa nào cần kiểm tra mở đầu tiên?",
        "options": {
            "A": "TCP/102",
            "B": "TCP/502",
            "C": "TCP/4840",
            "D": "TCP/2404"
        },
        "answer": "B"
    },
    {
        "id": "PLC-02",
        "category": "plc_scada",
        "source_doc": "02_plc_scada_modbus_guide",
        "question": "Khi SCADA gửi yêu cầu đọc thanh ghi Modbus Holding Registers tới PLC, Slave phản hồi mã ngoại lệ Exception Code 0x02 (Illegal Data Address). Nguyên nhân kỹ thuật điển hình nhất là gì?",
        "options": {
            "A": "Slave không hỗ trợ mã hàm Function Code được gọi",
            "B": "Gateway TCP-to-RTU không nhận được phản hồi từ thiết bị RS-485",
            "C": "Địa chỉ thanh ghi vượt ngoài phạm vi hoặc lệch chuẩn đánh số offset 0-based so với 1-based (ví dụ 40001 vs 0)",
            "D": "Giá trị ghi vào vượt quá giới hạn 16-bit của thanh ghi"
        },
        "answer": "C"
    },
    {
        "id": "PLC-03",
        "category": "plc_scada",
        "source_doc": "02_plc_scada_modbus_guide",
        "question": "Trên tuyến bus RS-485 (Modbus RTU) dài 250m nối 12 biến tần, truyền thông thường xuyên báo lỗi CRC và mất khung khi tăng baudrate. Giải pháp vật lý đúng chuẩn kỹ thuật là gì?",
        "options": {
            "A": "Đấu hình sao (star topology) và nối đất lớp chống nhiễu ở tất cả các thiết bị",
            "B": "Đấu nối daisy-chain, gắn điện trở đầu cuối 120 Ohm ở hai đầu xa nhất của bus và nối đất lớp chống nhiễu tại đúng 1 đầu",
            "C": "Đảo dây D+ (A) và D- (B) ở thiết bị cuối tuyến",
            "D": "Thay nguồn 24VDC bằng nguồn xoay chiều 24VAC"
        },
        "answer": "B"
    },
    {
        "id": "PLC-04",
        "category": "plc_scada",
        "source_doc": "02_plc_scada_modbus_guide",
        "question": "Một cảm biến áp suất xuất tín hiệu vòng dòng 4-20mA kết nối về kênh Analog Input của PLC. SCADA bất ngờ ghi nhận dòng đọc về là 0mA (dưới 3.6mA theo chuẩn NAMUR NE43). Kết luận nào chính xác nhất?",
        "options": {
            "A": "Áp suất đang ở mức 0% của dải đo bình thường",
            "B": "Cảm biến đang đo quá tải 100% dải đo",
            "C": "Đứt dây tín hiệu cảm biến, mất nguồn vòng 24VDC hoặc hở mạch (open circuit)",
            "D": "Tường lửa chặn cổng TCP/4840 của OPC UA"
        },
        "answer": "C"
    },
    {
        "id": "PLC-05",
        "category": "plc_scada",
        "source_doc": "02_plc_scada_modbus_guide",
        "question": "Trên PLC Siemens S7-1200, đèn BF LED nhấp nháy đỏ liên tục trong khi CPU vẫn có nguồn 24VDC ổn định. Đèn này cảnh báo sự cố gì?",
        "options": {
            "A": "Bus Fault — mất kết nối mạng truyền thông PROFIBUS/PROFINET tới trạm Remote I/O",
            "B": "CPU đang ở chế độ STOP do chưa chuyển công tắc sang RUN",
            "C": "Cảnh báo bảo trì pin dự phòng yếu (Maintenance demanded)",
            "D": "Lỗi chia cho 0 bên trong khối chương trình OB1"
        },
        "answer": "A"
    },
    {
        "id": "PLC-06",
        "category": "plc_scada",
        "source_doc": "02_plc_scada_modbus_guide",
        "question": "Driver SCADA kết nối tới PLC Siemens S7-1200 qua giao thức S7comm (ISO-TSAP). Cặp thông số cổng mặc định và vị trí Rack/Slot chuẩn của S7-1200 là gì?",
        "options": {
            "A": "TCP/502 và Rack 0, Slot 2",
            "B": "TCP/102 và Rack 0, Slot 1",
            "C": "TCP/4840 và Rack 1, Slot 0",
            "D": "TCP/20000 và Rack 0, Slot 1"
        },
        "answer": "B"
    },
    # --- 3. Hardware & OS Repair (6 questions) ---
    {
        "id": "HW-01",
        "category": "hardware_os",
        "source_doc": "03_hardware_os_repair_vi",
        "question": "Sau khi kỹ thuật viên reset BIOS về mặc định, máy tính công nghiệp chạy Windows bị màn hình xanh BSOD mã 0x0000007B (INACCESSIBLE_BOOT_DEVICE) ngay lúc khởi động. Nguyên nhân nào cần kiểm tra đầu tiên?",
        "options": {
            "A": "Hết dung lượng Inode trên phân vùng gốc",
            "B": "Sai chế độ điều khiển ổ cứng SATA/NVMe trong BIOS (ví dụ chuyển giữa AHCI và RAID/IDE)",
            "C": "Thiếu quyền NTFS 0x80070005 trên thư mục System32",
            "D": "Thanh RAM ECC gặp lỗi đơn bit SBE"
        },
        "answer": "B"
    },
    {
        "id": "HW-02",
        "category": "hardware_os",
        "source_doc": "03_hardware_os_repair_vi",
        "question": "Máy chủ Linux thu thập dữ liệu SCADA báo lỗi 'No space left on device' khi ghi file mới, tuy nhiên lệnh df -h cho thấy phân vùng /var vẫn còn trống 45GB. Nguyên nhân gốc có khả năng cao nhất là gì?",
        "options": {
            "A": "Hệ thống cạn kiệt Inode (df -i đạt 100%) do tồn đọng hàng triệu file nhỏ chưa dọn dẹp",
            "B": "Nhân Linux đã kích hoạt OOM-Killer do thiếu Swap",
            "C": "Mảng RAID 5 đã hỏng đồng thời 2 ổ cứng",
            "D": "CPU đang bị Thermal Throttling do khô keo tản nhiệt"
        },
        "answer": "A"
    },
    {
        "id": "HW-03",
        "category": "hardware_os",
        "source_doc": "03_hardware_os_repair_vi",
        "question": "Một máy chủ Historian dùng mảng RAID 5 gồm 4 ổ cứng vật lý. Hiện tại 1 ổ bị lỗi đỏ và mảng chuyển sang trạng thái Degraded. Điều gì sẽ xảy ra nếu thêm 1 ổ nữa bị hỏng trong lúc đang rebuild?",
        "options": {
            "A": "Mảng vẫn hoạt động bình thường nhờ cơ chế dual parity",
            "B": "Hệ thống tự động chuyển sang RAID 1 để bảo toàn dữ liệu",
            "C": "Mất toàn bộ dữ liệu trên mảng RAID 5 vì RAID 5 chỉ chịu lỗi tối đa 1 ổ",
            "D": "Chỉ mất dữ liệu lưu riêng trên 2 ổ hỏng, 2 ổ còn lại vẫn đọc bình thường"
        },
        "answer": "C"
    },
    {
        "id": "HW-04",
        "category": "hardware_os",
        "source_doc": "03_hardware_os_repair_vi",
        "question": "Máy tính công nghiệp mỗi lần rút điện đều bị sai ngày giờ hệ thống và khi bật lại báo 'CMOS Checksum Bad - Press F1 to Run Setup'. Cách khắc phục đúng là gì?",
        "options": {
            "A": "Chạy lệnh sfc /scannow trong WinRE",
            "B": "Thay pin CMOS CR2032 mới (điện áp chuẩn ~3V) và lưu lại cấu hình BIOS",
            "C": "Cập nhật driver card mạng và đồng bộ NTP",
            "D": "Thay bộ nguồn PSU công suất lớn hơn"
        },
        "answer": "B"
    },
    {
        "id": "HW-05",
        "category": "hardware_os",
        "source_doc": "03_hardware_os_repair_vi",
        "question": "Trong log dmesg của máy chủ Linux chạy dịch vụ thu thập dữ liệu xuất hiện dòng 'Out of memory: Killed process 4120 (collector)'. Nhận định nào đúng về cơ chế vừa xảy ra?",
        "options": {
            "A": "Ổ cứng hết dung lượng lưu trữ file log",
            "B": "Tiến trình bị rò rỉ bộ nhớ làm cạn RAM + Swap khiến nhân Linux kích hoạt OOM-Killer chấm dứt tiến trình có oom_score cao nhất",
            "C": "Thanh RAM ECC phát hiện lỗi đơn bit và tự tắt ứng dụng",
            "D": "Cổng mạng bị bão quảng bá làm treo tiến trình collector"
        },
        "answer": "B"
    },
    {
        "id": "HW-06",
        "category": "hardware_os",
        "source_doc": "03_hardware_os_repair_vi",
        "question": "Khi kiểm tra tình trạng ổ đĩa SSD/HDD máy chủ SCADA bằng S.M.A.R.T., nhóm chỉ số nào sau đây tăng nhanh là dấu hiệu cảnh báo hỏng phần cứng nghiêm trọng cần thay ổ sớm?",
        "options": {
            "A": "Power_On_Hours và Power_Cycle_Count",
            "B": "Reallocated_Sector_Ct (ID 5), Current_Pending_Sector (ID 197), Offline_Uncorrectable (ID 198)",
            "C": "Airflow_Temperature_Cel dưới 40 độ C",
            "D": "Total_LBAs_Read ổn định"
        },
        "answer": "B"
    },
    # --- 4. Industrial / OT Cybersecurity (6 questions) ---
    {
        "id": "SEC-01",
        "category": "ot_security",
        "source_doc": "04_ot_ics_cybersecurity_vi",
        "question": "Trong kiến trúc an toàn mạng công nghiệp theo mô hình Purdue (NIST SP 800-82 / IEC 62443), nhận định nào sau đây là KHÔNG đúng?",
        "options": {
            "A": "Level 3.5 (IDMZ) đóng vai trò vùng đệm bắt buộc giữa mạng IT (Level 4-5) và mạng OT (Level 0-3)",
            "B": "Bộ điều khiển PLC và RTU thuộc Level 1 (Basic Control)",
            "C": "Cho phép máy chủ ERP ở Level 4 kết nối TCP trực tiếp xuống PLC ở Level 1 để giảm độ trễ đọc dữ liệu",
            "D": "Thứ tự ưu tiên bảo mật trong môi trường OT thường là Availability -> Integrity -> Confidentiality (A-I-C)"
        },
        "answer": "C"
    },
    {
        "id": "SEC-02",
        "category": "ot_security",
        "source_doc": "04_ot_ics_cybersecurity_vi",
        "question": "Vì sao không nên chạy công cụ quét lỗ hổng chủ động cường độ cao (như nmap -A hoặc Nessus active exploit) trực tiếp trên mạng PLC đang vận hành sản xuất?",
        "options": {
            "A": "Vì các PLC công nghiệp chỉ dùng IPv6 nên nmap không quét được",
            "B": "Vì stack TCP/IP của PLC cũ rất nhỏ và chạy thời gian thực, quét chủ động dễ gây treo CPU PLC và dừng dây chuyền",
            "C": "Vì chuẩn IEC 62443 cấm sử dụng mọi loại giám sát mạng kể cả giám sát thụ động",
            "D": "Vì quét chủ động sẽ tự động chuyển khóa vật lý SIS sang chế độ RUN"
        },
        "answer": "B"
    },
    {
        "id": "SEC-03",
        "category": "ot_security",
        "source_doc": "04_ot_ics_cybersecurity_vi",
        "question": "Nhà máy muốn truyền dữ liệu lịch sử từ máy chủ Historian (mạng OT) sang mạng văn phòng IT để phân tích BI nhưng phải đảm bảo tuyệt đối về mặt vật lý không có bất kỳ gói tin nào đi ngược từ IT vào OT. Thiết bị nào đáp ứng yêu cầu này?",
        "options": {
            "A": "Switch Layer 2 hỗ trợ RSTP",
            "B": "Data Diode (Unidirectional Security Gateway — cổng truyền thông một chiều quang học)",
            "C": "DHCP Relay Agent (ip helper-address)",
            "D": "Modbus TCP-to-RTU Gateway"
        },
        "answer": "B"
    },
    {
        "id": "SEC-04",
        "category": "ot_security",
        "source_doc": "04_ot_ics_cybersecurity_vi",
        "question": "Để phòng ngừa nguy cơ mã độc kiểu TRITON/TRISIS ghi đè logic vào bộ điều khiển an toàn SIS (Safety Instrumented System) trong lúc nhà máy đang vận hành bình thường, biện pháp phần cứng trực tiếp và hiệu quả nhất là gì?",
        "options": {
            "A": "Để khóa vật lý của bộ điều khiển SIS ở chế độ PROGRAM để tiện cập nhật từ xa",
            "B": "Chuyển khóa vật lý của bộ điều khiển SIS sang chế độ RUN (không để ở PROGRAM hay REMOTE)",
            "C": "Tắt tường lửa DPI trên kênh dẫn Conduit để giảm độ trễ ngắt khẩn cấp",
            "D": "Đổi cổng Modbus sang UDP/161"
        },
        "answer": "B"
    },
    {
        "id": "SEC-05",
        "category": "ot_security",
        "source_doc": "04_ot_ics_cybersecurity_vi",
        "question": "Vì giao thức Modbus/TCP nguyên bản (TCP/502) truyền dạng rõ và không xác thực, kẻ tấn công cùng VLAN có thể gửi lệnh giả mạo thay đổi setpoint PLC. Giải pháp bảo vệ đúng chuẩn trong tài liệu là gì?",
        "options": {
            "A": "Mở thêm cổng TCP/102 cho toàn bộ mạng văn phòng Level 4",
            "B": "Phân đoạn VLAN, đặt tường lửa DPI chỉ allowlist IP SCADA hợp lệ cùng Function Code được phép, hoặc dùng Modbus/TCP Security (TLS cổng TCP/802)",
            "C": "Tắt hoàn toàn cơ chế ghi thanh ghi FC03 trên thiết bị Slave",
            "D": "Chỉ đổi địa chỉ IP của PLC sang dải 169.254.0.0/16"
        },
        "answer": "B"
    },
    {
        "id": "SEC-06",
        "category": "ot_security",
        "source_doc": "04_ot_ics_cybersecurity_vi",
        "question": "Mã độc công nghiệp nào nổi tiếng với khả năng nói trực tiếp các giao thức lưới điện IEC 60870-5-104 (TCP/2404), IEC 61850 và DNP3 để đóng/cắt máy cắt trạm biến áp gây mất điện diện rộng?",
        "options": {
            "A": "Stuxnet",
            "B": "TRITON / TRISIS",
            "C": "Industroyer / Industroyer2",
            "D": "WannaCry"
        },
        "answer": "C"
    },
]


def build_all(base_dir: Path) -> None:
    kb_dir = base_dir / "data" / "kb_sample"
    eval_dir = base_dir / "data" / "eval_sample"
    kb_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    (kb_dir / "01_network_troubleshooting_vi.md").write_text(KB_NETWORK_MD.strip() + "\n", encoding="utf-8")
    generate_plc_scada_pdf(kb_dir / "02_plc_scada_modbus_guide.pdf")
    (kb_dir / "03_hardware_os_repair_vi.md").write_text(KB_HARDWARE_MD.strip() + "\n", encoding="utf-8")
    (kb_dir / "04_ot_ics_cybersecurity_vi.md").write_text(KB_OT_SECURITY_MD.strip() + "\n", encoding="utf-8")

    eval_file = eval_dir / "dev_benchmark.jsonl"
    with eval_file.open("w", encoding="utf-8") as fh:
        for q in DEV_BENCHMARK_QUESTIONS:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")

    print(f"Generated 4 KB documents (including Unicode table PDF) in {kb_dir}")
    print(f"Generated {len(DEV_BENCHMARK_QUESTIONS)} labeled industrial MCQs in {eval_file}")


if __name__ == "__main__":
    build_all(Path(__file__).resolve().parents[1])
