# Douyin Local SRT

Tool Windows chạy hoàn toàn trên máy để biến video tiếng Trung/Douyin thành SRT tiếng Việt tự nhiên theo ngữ cảnh, phân biệt người nói và tạo giọng Việt riêng cho từng nhân vật.

Có thể chọn cùng lúc nhiều video. Tool xếp hàng và chạy tuần tự từng video, sau đó trả một file ZIP chứa toàn bộ SRT; bảng biên tập hiển thị video cuối cùng trong hàng đợi.

## Cấu hình khuyến nghị

| VRAM | ASR | Model dịch Ollama | Ghi chú |
|---|---|---|---|
| RTX 3060 desktop 12 GB | Qwen3-ASR-1.7B | `qwen3.5:9b` | Chất lượng cao nhất trong cấu hình mục tiêu |
| RTX 3060 laptop 6 GB | Qwen3-ASR-1.7B | `qwen3.5:4b` | Cân bằng tốc độ/chất lượng |
| 4 GB VRAM | Qwen3-ASR-0.6B | `qwen3.5:4b` | GPU + RAM; chậm hơn vì model không nằm trọn trong VRAM |

RAM 32 GB và SSD trống khoảng 25–40 GB là phù hợp. Tool không phát sinh phí theo video; lần đầu cần mạng để tải model. Điện và phần cứng vẫn là chi phí thực tế.

## Cài đặt

1. Cài [FFmpeg](https://ffmpeg.org/) và [Ollama](https://ollama.com/), bảo đảm hai lệnh `ffmpeg` và `ollama` chạy được trong PowerShell.
2. Mở PowerShell trong thư mục dự án rồi chạy:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\install.ps1
```

3. Tải model dịch theo VRAM:

```powershell
# RTX 3060 12 GB
ollama pull qwen3.5:9b

# Chế độ nhanh hơn nhưng chất lượng thấp hơn
ollama pull qwen3.5:4b
```

4. Nếu dùng phân vai, tạo token **Read** miễn phí ở Hugging Face và chấp nhận điều kiện của model pyannote. Máy dùng runtime mới chọn `speaker-diarization-community-1`; runtime tương thích CUDA 12.4 chọn `speaker-diarization-3.1`. Token chỉ dùng để tải model; nhận dạng chạy local.
5. Chạy giao diện:

```powershell
.\run.ps1
```

Trên Windows có thể bấm đúp `CAI_DAT.bat` để cài và `CHAY_TOOL.bat` để mở. Lần đầu cần mạng và có thể mất khá lâu do phải tải thư viện/model. Các lần chạy video sau xử lý local, không tốn phí API.

## Quy trình chất lượng

1. FFmpeg tách âm thanh mono 16 kHz.
2. Qwen3-ASR nhận dạng tiếng Trung; ForcedAligner căn mốc thời gian ký tự/từ.
3. pyannote Community-1 gắn `SPEAKER_00`, `SPEAKER_01`… theo giọng nói.
4. Qwen3.5 nhìn các khung hình đại diện để xác định nhân vật, giới tính và vai trò; sau đó đọc toàn bộ transcript để lập hồ sơ bối cảnh, xưng hô, tên riêng, tiếng lóng và trò đùa.
5. Dịch theo cụm có phần lời trước/sau làm ngữ cảnh, giữ nguyên ID và timestamp.
6. Lượt QC thứ hai sửa câu cứng, kiểm tra tên/số/phủ định/xưng hô và tốc độ đọc.
7. Người dùng sửa trực tiếp trong bảng rồi xuất SRT UTF-8 BOM.
8. VieNeu-TTS tạo giọng Việt theo bảng speaker; có preset hoặc clone từ WAV mẫu 3–5 giây.

ASR, phân vai, dịch và TTS được nạp **nối tiếp**, nên không cùng chiếm VRAM. Với sản lượng 8–10 video ngắn/ngày, nên chạy hàng đợi từng video thay vì xử lý đồng thời.

## Thử lõi dịch trước khi tải model ASR

Giao diện nhận cả file `.srt` tiếng Trung. Vì vậy có thể thử phần hiểu ngữ cảnh/dịch/QC chỉ với Ollama, rồi cài các gói ASR nặng sau.

## Giới hạn cần biết

- Không hệ local nào bảo đảm đúng 100%; video có nhạc lớn, tiếng địa phương nặng, nói chồng hoặc chữ chơi âm vẫn cần người duyệt.
- pyannote phân biệt các cụm giọng, không tự biết tên thật của nhân vật. Có thể sửa cột “Người nói” trong bảng.
- File `dubbed_voices.wav` là track lời thoại. Giữ nhạc/hiệu ứng nền sạch cần thêm bước tách vocal/nhạc và trộn lại.
- Chỉ clone giọng khi có quyền hoặc sự đồng ý của chủ giọng.

## Kiểm thử

```powershell
.\.venv312\Scripts\python.exe -m pytest
```
