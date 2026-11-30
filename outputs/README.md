# outputs/

Mọi thứ trong thư mục này sinh lại được từ code và data nên không commit (xem `.gitignore`); riêng file này được commit.
Chỉ có kết quả trên **video thật** (QĐ-31, QĐ-32). Sắp xếp lại ngày 2026-11-30.

```
outputs/
├── danh_gia_bang_mat/   ← VIỆC CỦA NGƯỜI DÙNG: clip lượt chuyển camera MEVA + chuyen_camera.csv (điền cột danh_gia); xem HUONG_DAN.txt
├── ket_qua_cuoi/        Kết quả cuối trên bản gộp đủ (chế độ ca_hai): <cảnh>/ = lần chạy 1, <cảnh>_lap2/ = lần 2 (giống hệt từng byte)
│   └── do_ben/          Đo "bão ID" theo từng giây trên bản cuối (do_ben.json, do_ben.png)
├── moc_truoc_khi_sua/   Mốc để so sánh: hệ thống trước đợt sửa (code cc98b07); BANG_MOC.md là bảng số
│   └── do_ben/          Mốc của phép đo bão ID (dùng cho --so-voi của tools.chan_doan_do_ben)
├── explain/             Ảnh minh họa từng bước cho báo cáo/bảo vệ (các lệnh python -m tools.minh_hoa_*)
├── xac_nhan/            Ảnh để người dùng xác nhận (ví dụ bố trí camera MEVA)
├── luu_tru/             Lượt chạy thử nghiệm trung gian (đợt 1–2) và thí nghiệm cũ (worktree_cu/, có README khôi phục).
│                        Xóa được để lấy lại ~0,6 GB; số liệu chính đã chép vào docs/quyet_dinh_thiet_ke.md và BAN_GIAO.md
└── he_thong/<cảnh>/     (tạo khi chạy) thư mục mặc định của python chay.py --scene data/canh/<cảnh>
```

Tạo lại kết quả cuối: `python chay.py --scene data/canh/<cảnh> --che-do ca_hai --out outputs/ket_qua_cuoi/<cảnh>`.
Quy ước cho lượt chạy mới: một thư mục riêng `outputs/<giai_doan>/<NN_ten_ngan>/`; `chay.py` tự ghi kèm `config.yaml` đã dùng.
