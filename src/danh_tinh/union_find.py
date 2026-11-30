"""Union-find (rừng các tập rời nhau) có thêm cặp cấm, dùng cho bước gộp Kruskal (src/danh_tinh/gop_kruskal.py).

Mỗi phần tử (tracklet, đánh số 0 … n−1) thuộc đúng một nhóm. Mỗi nhóm là một cây: phần tử trỏ tới cha, gốc cây
trỏ tới chính nó và đại diện cho cả nhóm.
- find(i): đi theo cha tới gốc, rồi nối thẳng mọi phần tử trên đường đi vào gốc (nén đường đi) để lần sau nhanh.
- Gộp hai nhóm: gốc có số lớn hơn trỏ vào gốc có số nhỏ hơn (luật cố định nên lần chạy nào cũng ra cùng một cây).
Thêm so với union-find thường: gốc giữ danh sách thành viên, tập frame nhóm có mặt, và tập phần tử bị cấm ghép với
bất kỳ thành viên nào. Hai nhóm X, Y bị chặn khi ∃ x ∈ X, y ∈ Y mà (x, y) là cặp cấm; gộp thì hợp các tập lại.
"""
from __future__ import annotations

from collections.abc import Collection, Sequence


class ConstrainedForest:
    """Các nhóm phần tử 0 … n−1, ban đầu mỗi phần tử một nhóm; `cannot[i]` = các phần tử không được cùng nhóm với i."""

    def __init__(self, frames: Sequence[Collection[int]], cannot: Sequence[Collection[int]]):
        count = len(frames)
        self._parent = list(range(count))
        self._members = [[i] for i in range(count)]
        self._frames = [set(f) for f in frames]
        self._cannot = [set(c) for c in cannot]

    def find(self, i: int) -> int:
        """Gốc của nhóm chứa i (kèm nén đường đi)."""
        root = i
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[i] != root:
            parent = self._parent[i]
            self._parent[i] = root
            i = parent
        return root

    def blocked(self, root_a: int, root_b: int) -> bool:
        """Có thành viên nào của nhóm b bị cấm ghép với một thành viên của nhóm a không."""
        forbidden = self._cannot[root_a]
        return any(member in forbidden for member in self._members[root_b])

    def try_merge(self, i: int, j: int) -> bool:
        """Gộp nhóm của i và nhóm của j nếu chúng khác nhau và không vướng cặp cấm; trả về True nếu đã gộp."""
        root_a, root_b = self.find(i), self.find(j)
        if root_a == root_b or self.blocked(root_a, root_b):
            return False
        keep, gone = min(root_a, root_b), max(root_a, root_b)
        self._parent[gone] = keep
        self._members[keep].extend(self._members[gone])
        self._frames[keep] |= self._frames[gone]
        self._cannot[keep] |= self._cannot[gone]
        self._members[gone] = []
        self._frames[gone] = set()
        self._cannot[gone] = set()
        return True

    def roots(self) -> list[int]:
        """Gốc của mọi nhóm, tăng dần."""
        return [i for i in range(len(self._parent)) if self._parent[i] == i]

    def members(self, root: int) -> list[int]:
        """Thành viên của nhóm có gốc `root`, tăng dần."""
        return sorted(self._members[root])

    def size_in_frames(self, root: int) -> int:
        """Số frame khác nhau mà nhóm có mặt (một người hai camera cùng thấy ở một frame vẫn tính một frame)."""
        return len(self._frames[root])
