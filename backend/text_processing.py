"""Module xử lý văn bản và chuẩn hóa phát âm tiếng Việt cho Voicebot VNPost.

Nhiệm vụ chính:
- Lọc từ đệm đơn thuần (`is_filler`) để tránh gọi LLM vô ích.
- Làm sạch ký hiệu Markdown (`clean_md`) giữ văn bản đàm thoại tự nhiên.
- Chuẩn hóa số liệu, ngày giờ, SĐT/tổng đài, biểu cước, kích thước, mã vận đơn và tên dịch vụ (`normalize_tts`, `split_tts`).
- Tách câu và gom nhịp streaming từ LLM (`TTSStreamer`).
"""

from __future__ import annotations

import re

from num2words import num2words

from backend.config import settings

# =============================================================================
# 1. Lọc từ đệm nhận dạng giọng nói (ASR Filler Filter)
# =============================================================================
FILLER_WORDS = {"ừ", "ừm", "ờ", "ờm", "à", "ư", "hử", "hả", "ơ", "ớ", "ể"}
_FILLER_RE = re.compile(r"\b(?:à\s+mà|ừ\s+thì|ờ\s+thì)\b|[^\w\s]+")


def is_filler(text: str) -> bool:
    """Kiểm tra transcript đầu vào có rỗng hoặc chỉ toàn từ đệm (ừ, à, ờ...) hay không."""
    return all(w in FILLER_WORDS for w in _FILLER_RE.sub(" ", text.lower()).split())


# =============================================================================
# 2. Làm sạch Markdown cho kênh thoại (Markdown Cleaner)
# =============================================================================
_MD_RE = re.compile(r"!?\[([^\]]*)\]\([^)]+\)|\(\s*https?://[^\s)]+\s*\)|https?://\S+|[*_`~#]+")
_BULLET_RE = re.compile(r"^(?:[-+•>]|[0-9]+[.)])\s+")


def clean_md(text: str) -> str:
    """Làm sạch ký hiệu Markdown, ảnh/link, URL, trích dẫn và gạch đầu dòng."""
    if not text:
        return ""
    s = _MD_RE.sub(lambda m: m.group(1) or (" " if m.group(0).startswith(("http", "(")) else ""), text)
    return " ".join(_BULLET_RE.sub("", s.lstrip()).split())


# =============================================================================
# 3. Chuẩn hóa phát âm tiếng Việt cho TTS (5 regex gọn)
# =============================================================================
DIGITS_VI = {
    "0": "không", "1": "một", "2": "hai", "3": "ba", "4": "bốn",
    "5": "năm", "6": "sáu", "7": "bảy", "8": "tám", "9": "chín",
}
LETTERS_VI = {
    "A": "a", "B": "bê", "C": "xê", "D": "đê", "E": "e", "F": "ép",
    "G": "gờ", "H": "hát", "I": "i", "J": "giây", "K": "ca", "L": "lờ",
    "M": "mờ", "N": "nờ", "O": "o", "P": "pê", "Q": "quy", "R": "rờ",
    "S": "ét", "T": "tê", "U": "u", "V": "vê", "W": "vê kép", "X": "ích",
    "Y": "y", "Z": "dét",
}
UNITS_VI = {
    "kg": "ki lô gam", "g": "gam", "gr": "gam",
    "km": "ki lô mét", "m": "mét", "cm": "xen ti mét", "mm": "mi li mét",
    "ml": "mi li lít", "l": "lít",
    "đ": "đồng", "đồng": "đồng", "vnd": "đồng", "vnđ": "đồng",
    "k": "nghìn", "tr": "triệu", "usd": "đô la mỹ",
    "%": "phần trăm", "h": "giờ", "p": "phút",
}
BRANDS_VI = {
    "my vietnam post": "mai việt nam pốt",
    "vietnam post": "việt nam pốt",
    "vnpost.vn": "vi en pốt chấm vê en",
    "vnpost": "vi en pốt",
    "ems": "e mờ ét",
    "cod": "xê ô đê",
}
_ALNUM_VI = {**DIGITS_VI, **LETTERS_VI}
_UNIT_PAT = "|".join(re.escape(u) for u in sorted(UNITS_VI, key=len, reverse=True))
_BRAND_PAT = "|".join(re.escape(k) for k in sorted(BRANDS_VI, key=len, reverse=True))
_END = r"(?=$|[\s.,;:!?)\]}'\"”’…–-])"
_D, _M, _Y = r"(?:0?[1-9]|[12][0-9]|3[01])", r"(?:0?[1-9]|1[0-2])", r"(?:19|20)[0-9]{2}"

# 1) Tên dịch vụ & website hiển thị nguyên bản trên UI nhưng cần phiên âm cho Zero-TTS
BRAND_RE = re.compile(rf"\b({_BRAND_PAT})\b", re.IGNORECASE)

# 2) Giờ (7h30p, 07:30, 18:00), ngày (19/11/2026, ngày 15/10, 05/2026, năm 2026) và 24/7
DATE_TIME_RE = re.compile(
    rf"\b([01]?[0-9]|2[0-3])\s*(?:[Hh]|:)\s*([0-5][0-9])(?:[Pp]\b|\b)"
    rf"|\b(?:ngày\s+)?({_D})\s*[/.-]\s*({_M})\s*[/.-]\s*({_Y}){_END}"
    rf"|\bngày\s+({_D})\s*/\s*({_M}){_END}"
    rf"|\b(?:tháng\s+({_M})\s*[/.-]\s*|({_M})\s*/\s*|năm\s+)({_Y}){_END}"
    rf"|\b(24\s*/\s*7)\b",
    re.IGNORECASE,
)

# 3) Tổng đài & SĐT VNPost: 1900-545481, 1900 54 54 81, (+84) 24..., 024 3768 9363, 0912.345.678
PHONE_RE = re.compile(
    rf"(?:\(?\+[0-9]+\)?|\(0[0-9]+\)|\b0[0-9]+|\b1[89]00)(?:[\s.-][0-9]+){{1,3}}\b"
    rf"(?!\s*(?:{_UNIT_PAT}){_END})",
    re.IGNORECASE,
)

# 4) Kích thước (30x20x10cm -> nhân), khoảng (- -> đến) và nấc cước/phân số (50.000 đồng/kg, 2/3 -> trên)
OP_RE = re.compile(
    rf"(?<=[0-9])\s*([x×])\s*(?=[0-9]+(?:[.,][0-9]+)?(?:\s*[x×]\s*[0-9]+(?:[.,][0-9]+)?)*(?:\s*(?:cm|mm|m))?{_END})"
    rf"|([0-9](?:\s*(?:{_UNIT_PAT}|giờ|phút))?)\s*[-–]\s*(?=[0-9]|ngày\b|thứ\b|chủ nhật\b)"
    rf"|([0-9]\s*(?:{_UNIT_PAT}))\s*/\s*(?:({_UNIT_PAT}){_END}|(?=\w))"
    rf"|(?<=[0-9])\s*/\s*(?=[0-9])",
    re.IGNORECASE,
)

# 5) Token số + đơn vị đo, tiền cách khoảng (100 000 đồng), số >= 5 chữ số và mã vận đơn / tên dịch vụ gắn số
TOKEN_RE = re.compile(
    rf"(?<![A-Za-z0-9.,])(\+)?(?:"
    rf"(?P<num>[0-9]{{1,3}}(?:\s[0-9]{{3}})+(?=\s*(?:{_UNIT_PAT}){_END})|[0-9]+(?:[.,][0-9]+)*)"
    rf"(?:\s*(?P<unit>{_UNIT_PAT}))?"
    rf"|(?P<code>(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]+)"
    rf"){_END}",
    re.IGNORECASE,
)
_INLINE_NUM_RE = re.compile(r"[0-9]+")


# --- Các hàm nhánh hỗ trợ ---
def _read_digits(tok: str) -> str:
    """Đọc từng chữ số từ trái sang phải (vd: 2026 -> 'hai không hai sáu')."""
    return " ".join(DIGITS_VI.get(c, c) for c in tok)


def _format_date_time(m: re.Match[str]) -> str:
    """Chuẩn hóa giờ (7h30p, 07:30), ngày (DD/MM/YYYY, ngày DD/MM, MM/YYYY, năm YYYY) và 24/7."""
    h, mins, d, mon, y, dm_d, dm_m, my1, my2, my_y, h24 = m.groups()
    if h24:
        return "hai tư trên bảy"
    if h is not None:
        m_int = int(mins)
        return f"{int(h)} giờ" if m_int == 0 else (f"{int(h)} giờ không {m_int}" if m_int < 10 else f"{int(h)} giờ {m_int}")
    if d:
        return f"ngày {int(d)} tháng {int(mon)} năm {_read_digits(y)}"
    if dm_d:
        return f"ngày {int(dm_d)} tháng {int(dm_m)}"
    my_m = my1 or my2
    return (f"tháng {int(my_m)} " if my_m else "") + f"năm {_read_digits(my_y)}"


def _format_phone(m: re.Match[str]) -> str:
    """Đọc từng chữ số cho SĐT, mã vùng quốc tế và tổng đài 1800/1900."""
    raw = m.group(0)
    digits = "".join(c for c in raw if c.isdigit())
    return raw if len(digits) < 5 else ("cộng " if "+" in raw else "") + _read_digits(digits)


def _format_op(m: re.Match[str]) -> str:
    """Đọc kích thước ('nhân'), khoảng ('đến') và nấc cước/phân số ('trên')."""
    if m.group(1):
        return " nhân "
    if m.group(2):
        return f"{m.group(2)} đến "
    if m.group(3):
        return f"{m.group(3)} trên {UNITS_VI[m.group(4).lower()] if m.group(4) else ''}"
    return " trên "


def _is_thousands(tok: str, unit: str) -> bool:
    """Kiểm tra số phân tách hàng nghìn (vd: 25.000, 1.000.000, 25,000 đồng)."""
    if "." in tok and "," in tok:
        return False
    sep = "." if "." in tok else ","
    parts = tok.split(sep)
    return (
        not parts[0].startswith("0")
        and len(parts[0]) <= 3
        and all(len(p) == 3 for p in parts[1:])
        and (sep == "." or len(parts) >= 3 or unit in (" đồng", " nghìn", " triệu", " đô la mỹ"))
    )


def _read_dec(left: str, right: str) -> str:
    """Đọc số thập phân (giữ các số 0 ngay sau dấu phẩy, vd: 2.05 -> 'hai phẩy không năm')."""
    dec_val = right.lstrip("0")
    zeros = "không " * (len(right) - len(dec_val))
    return f"{num2words(int(left), lang='vi')} phẩy {zeros + num2words(int(dec_val), lang='vi') if dec_val else zeros.strip()}"


def _read_token(m: re.Match[str]) -> str:
    """Đọc token số, đơn vị bưu chính, mã vận đơn hoặc tên dịch vụ gắn số."""
    if code := m.group("code"):
        if code.isupper() or sum(c.isdigit() for c in code) >= 5:
            return " ".join(_ALNUM_VI[c] for c in code.upper() if c in _ALNUM_VI)
        return " ".join(_INLINE_NUM_RE.sub(lambda d: f" {num2words(int(d.group(0)), lang='vi')} ", code).split())
    plus = "cộng " if m.group(1) else ""
    num = m.group("num").replace(" ", "")
    unit = f" {UNITS_VI[m.group('unit').lower()]}" if m.group("unit") else ""
    if num.isdigit():
        if plus or (num.startswith("0") and len(num) > 1) or (len(num) > 4 and not unit):
            return plus + _read_digits(num) + unit
        return num2words(int(num), lang="vi") + unit
    if _is_thousands(num, unit):
        return num2words(int(num.replace(".", "").replace(",", "")), lang="vi") + unit
    if num.count(".") + num.count(",") == 1:
        return _read_dec(*num.split("." if "." in num else ",")) + unit
    return m.group(0)


# --- Các hàm chính xử lý TTS ---
def normalize_tts(text: str) -> str:
    """Chuẩn hóa văn bản VNPost sang lời phát âm tự nhiên cho Zero-TTS qua đúng 5 bước regex."""
    text = BRAND_RE.sub(lambda m: BRANDS_VI[m.group(1).lower()], text)
    text = DATE_TIME_RE.sub(_format_date_time, text)
    text = PHONE_RE.sub(_format_phone, text)
    text = OP_RE.sub(_format_op, text)
    return TOKEN_RE.sub(_read_token, text)


def split_tts(text: str, limit: int | None = None) -> list[str]:
    """Cắt câu dài thành các đoạn vừa ngưỡng Zero-TTS (ưu tiên cắt tại dấu phẩy ở nửa sau)."""
    max_len = limit if limit is not None else settings.tts_split_limit
    parts: list[str] = []
    while len(text) > max_len:
        cut = text.rfind(",", 0, max_len)
        if cut < max_len // 2:
            cut = text.rfind(" ", 0, max_len)
        split_at = cut + 1 if cut > 0 else max_len
        parts.append(text[:split_at].strip())
        text = text[split_at:].strip()
    if text:
        parts.append(text)
    return parts


# =============================================================================
# 4. Bộ đệm tách câu từ LLM Streaming cho TTS (TTSStreamer)
# =============================================================================
REMAINDER_NOTE = "Phần còn lại đã được hiển thị trên màn hình."
_SENT_SPLIT_RE = re.compile(
    r"(?<!\b[Tt][PpXxTt]\.)"                     # Tránh cắt nhầm tại TP., TX., TT.
    r"(?<!\b[A-Z]\.)(?<!\bv\.v\.)(?<!\.\.)"      # Tránh cắt nhầm tại tên viết tắt, "v.v." và "..."
    r"(?<!\b[0-9]\.)(?<!\b[0-9]{2}\.)"           # Tránh cắt nhầm tại số thứ tự danh sách (1., 2., 10.)
    r"(?<=[.!?…])\s+|\n+"                        # Cắt câu khi gặp dấu kết câu + khoảng trắng hoặc xuống dòng
)


class TTSStreamer:
    """Bộ tách câu và chuẩn hóa luồng văn bản thoại từ LLM sang TTS theo thời gian thực."""

    def __init__(
        self,
        min_chars: int | None = None,
        max_sentences: int | None = None,
        max_chars: int | None = None,
    ) -> None:
        self.min_chars = min_chars if min_chars is not None else settings.tts_min_chars
        self.max_sentences = max_sentences if max_sentences is not None else settings.tts_max_sentences
        self.max_chars = max_chars if max_chars is not None else settings.tts_max_chars
        self.buf = ""
        self.hold = ""
        self.sent_count = 0
        self.total_chars = 0
        self.capped = False

    @staticmethod
    def _format(sentences: list[str]) -> list[str]:
        return [chunk for s in sentences for chunk in split_tts(normalize_tts(s))]

    def _emit(self, text: str, out: list[str], end: bool = False) -> None:
        if self.capped:
            return
        cleaned = clean_md(text)
        if not any(c.isalnum() for c in cleaned):
            return
        if self.hold:
            cleaned, self.hold = f"{self.hold} {cleaned}", ""
        if not end and len(cleaned) < self.min_chars:
            self.hold = cleaned
            return
        if self.sent_count >= self.max_sentences or (
            (self.total_chars + len(cleaned)) > self.max_chars and self.sent_count > 0
        ):
            self.capped, self.hold = True, ""
            out.append(REMAINDER_NOTE)
            return
        self.sent_count += 1
        self.total_chars += len(cleaned)
        out.append(cleaned)

    def flush(self) -> list[str]:
        if self.capped:
            self.buf, self.hold = "", ""
            return []
        out: list[str] = []
        if buf := self.buf:
            self.buf = ""
            self._emit(buf, out, end=True)
        if held := self.hold:
            self.hold = ""
            self._emit(held, out, end=True)
        return self._format(out)

    def feed(self, delta: str | None = None) -> list[str]:
        if delta is None:
            return self.flush()
        if self.capped or not delta:
            return []
        self.buf += delta
        out: list[str] = []
        parts = _SENT_SPLIT_RE.split(self.buf)
        if len(parts) > 1:
            for part in parts[:-1]:
                self._emit(part, out)
                if self.capped:
                    self.buf = ""
                    break
            else:
                self.buf = parts[-1]
        return self._format(out)
