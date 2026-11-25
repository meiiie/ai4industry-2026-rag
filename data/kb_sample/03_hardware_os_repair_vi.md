# Sổ tay Sửa chữa Phần cứng Máy tính và Hệ điều hành Công nghiệp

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
