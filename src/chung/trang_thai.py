"""Hằng số trạng thái của track, dùng chung cho bám người, nối tracklet và chấm điểm.

Vòng đời: tentative (mới thấy, chờ xác nhận) → confirmed (đã xác nhận) → merged (đang dính
người khác trong blob gộp) hoặc static (đứng yên, đã bị MOG2 nuốt vào nền) → lost (đã mất).
"""

# Mọi trạng thái có thể có, theo thứ tự vòng đời.
STATES = ("tentative", "confirmed", "merged", "static", "lost")

# Track còn "sống" và đã được xác nhận là người: dùng khi cần lấy hộp của track đang theo dõi
# (nối tracklet, cập nhật nền, chấm không đáp án, lấy lần xuất hiện của track để mô tả ngoại hình).
ACTIVE_STATES = ("confirmed", "merged", "static")

# Trạng thái được tính khi chấm MOTA/IDF1/precision (cùng thành viên với ACTIVE_STATES, nhưng là
# tập hợp vì chỉ dùng để kiểm tra "có thuộc không"): tentative và lost không bao giờ được chấm.
SCORED_TRACK_STATES = frozenset(ACTIVE_STATES)

# Trạng thái mà vị trí chân còn đáng tin để chiếu xuống sàn: bỏ merged vì khung đang dính người
# khác nên cạnh dưới không phải chân của người đó.
RELIABLE_FOOT_STATES = ("confirmed", "static")

# Trạng thái mà khi có detection sạch khớp thì track quay lại confirmed.
RESUMABLE_STATES = ("merged", "static")
