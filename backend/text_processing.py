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
FILLER_WORDS = {"ừm", "ờm", "à", "ư", "hử", "ơ", "ớ", "ể"}
_FILLER_RE = re.compile(r"\b(?:à\s+mà|ừ\s+thì|ờ\s+thì)\b|[^\w\s]+")


def is_filler(text: str) -> bool:
    """Kiểm tra transcript đầu vào có rỗng hoặc chỉ toàn từ đệm (ừm, ờm, à...) hay không."""
    return all(w in FILLER_WORDS for w in _FILLER_RE.sub(" ", text.lower()).split())


# =============================================================================
# 2. Làm sạch Markdown cho kênh thoại (Markdown Cleaner)
# =============================================================================
_MD_RE = re.compile(
    r"!\[[^\]]*\]\([^)]+\)"
    r"|\[([^\]]*)\]\([^)]+\)"
    r"|\(\s*https?://[^\s)]+\s*\)"
    r"|https?://(?:www\.)?([A-Za-z0-9.-]+\.[A-Za-z]{2,})\S*"
    r"|[*_`~#]+"
)
_TABLE_DIV_RE = re.compile(r"(?:^|\|)\s*:?-{2,}:?\s*(?=\||$)")
_BULLET_RE = re.compile(r"^(?:[-+•>]|[0-9]+[.)])\s+")


def _replace_md(m: re.Match[str]) -> str:
    """Giữ nhãn `[text](url)`, giữ tên miền của URL trần (bảo toàn dấu câu cuối) và xóa cú pháp MD."""
    if m.group(1) is not None:
        return m.group(1)
    if domain := m.group(2):
        raw = m.group(0)
        stripped = raw.rstrip(".,;:!?)")
        return domain + raw[len(stripped) :]
    return " " if m.group(0).startswith("(") else ""


def clean_md(text: str) -> str:
    """Làm sạch ký hiệu Markdown, ảnh/link, URL, bảng biểu, trích dẫn và gạch đầu dòng."""
    if not text:
        return ""
    s = _MD_RE.sub(_replace_md, text)
    if "|" in s:
        s = _TABLE_DIV_RE.sub("", s).strip(" |")
        s = re.sub(r"\s*\|\s*", ", ", s)
    return " ".join(_BULLET_RE.sub("", s.lstrip()).split())


# =============================================================================
# 3. Chuẩn hóa phát âm tiếng Việt cho TTS (5 regex gọn)
# =============================================================================
DIGITS_VI = {
    "0": "không", "1": "một", "2": "hai", "3": "ba", "4": "bốn",
    "5": "năm", "6": "sáu", "7": "bảy", "8": "tám", "9": "chín",
}
LETTERS_VI = {
    "A": "a", "B": "bê", "C": "xê", "D": "đê", "Đ": "đê", "E": "e", "F": "ép",
    "G": "gờ", "H": "hát", "I": "i", "J": "giây", "K": "ca", "L": "lờ",
    "M": "mờ", "N": "nờ", "O": "o", "P": "pê", "Q": "quy", "R": "rờ",
    "S": "ét", "T": "tê", "U": "u", "V": "vê", "W": "vê kép", "X": "ích",
    "Y": "y", "Z": "dét",
}
UNITS_VI = {
    "kg": "ki lô gam", "g": "gam", "gr": "gam",
    "km": "ki lô mét", "m": "mét", "cm": "xen ti mét", "mm": "mi li mét",
    "m2": "mét vuông", "m²": "mét vuông", "cm2": "xen ti mét vuông", "cm²": "xen ti mét vuông",
    "m3": "mét khối", "m³": "mét khối", "cm3": "xen ti mét khối", "cm³": "xen ti mét khối",
    "ml": "mi li lít", "l": "lít",
    "đ": "đồng", "đồng": "đồng", "vnd": "đồng", "vnđ": "đồng",
    "k": "nghìn", "tr": "triệu", "tỷ": "tỷ", "usd": "đô la mỹ",
    "%": "phần trăm", "h": "giờ", "p": "phút",
}
BRANDS_VI = {
    "my vietnam post": "mai việt nam pốt",
    "vietnam post": "việt nam pốt",
    "my.vnpost.vn": "mai chấm vi en pốt chấm vê en",
    "vnpost.vn": "vi en pốt chấm vê en",
    "ems.com.vn": "e mờ ét chấm com chấm vê en",
    "buudien.vn": "bưu điện chấm vê en",
    "postmart.vn": "pốt mát chấm vê en",
    "vnpost": "vi en pốt",
    "postmart": "pốt mát",
    "postpay": "pốt pây",
    "vpostcode": "vi pốt cốt",
    "ems": "e mờ ét",
    "cod": "xê ô đê",
    "bđvhx": "bưu điện văn hóa xã",
    "bccp": "bưu chính chuyển phát",
    "bđvn": "bưu điện việt nam",
    "bhxh": "bảo hiểm xã hội",
    "bhyt": "bảo hiểm y tế",
    "tthc": "thủ tục hành chính",
    "ubnd": "ủy ban nhân dân",
    "cccd": "căn cước công dân",
    "cmnd": "chứng minh nhân dân",
    "sđt": "số điện thoại",
    "gtgt": "giá trị gia tăng",
    "vat": "vê a tê",
    "nđ-cp": "nghị định chính phủ",
    "qđ": "quyết định",
    "tp. hcm": "thành phố hồ chí minh",
    "tp.hcm": "thành phố hồ chí minh",
    "tphcm": "thành phố hồ chí minh",
}
_ALNUM_VI = {**DIGITS_VI, **LETTERS_VI}
_UNIT_PAT = "|".join(re.escape(u) for u in sorted(UNITS_VI, key=len, reverse=True))
_BRAND_PAT = "|".join(re.escape(k) for k in sorted(BRANDS_VI, key=len, reverse=True))
_END = r"(?=$|[\s.,;:!?)\]}'\"”’…–-])"
_NO_UNIT = rf"(?!\s*(?:{_UNIT_PAT}|giờ|phút|giây|ngày|tuần|tháng|năm|đơn|lần|kiện)\b)"
_D, _M, _Y = r"(?:0?[1-9]|[12][0-9]|3[01])", r"(?:0?[1-9]|1[0-2])", r"(?:19|20)[0-9]{2}"

# 1) Tên dịch vụ, website & từ viết tắt nghiệp vụ VNPost cần phiên âm cho Zero-TTS
BRAND_RE = re.compile(rf"\b({_BRAND_PAT})\b", re.IGNORECASE)

# 2) Giờ (7h30p, 7h5, 07:30, 18:00), ngày/khoảng ngày giao hàng, tháng/năm và 24/7
DATE_TIME_RE = re.compile(
    rf"\b(?P<h>[01]?[0-9]|2[0-3])(?:\s*[Hh]\s*(?P<m1>[0-5]?[0-9])(?:[Pp]\b|\b)|\s*:\s*(?P<m2>[0-5][0-9])\b)"
    rf"|\b(?:ngày\s+)?(?P<d>{_D})\s*[/.-]\s*(?P<mon>{_M})\s*[/.-]\s*(?P<y>{_Y}){_END}"
    rf"|\b(?P<p1>ngày|từ|đến|giao|vào|hôm|dự kiến)\s+(?P<rd1>{_D})\s*[-–]\s*(?P<rd2>{_D})\s*/\s*(?P<rm>{_M}){_NO_UNIT}{_END}"
    rf"|\b(?:(?P<p2>ngày)\s+(?P<d1>{_D})\s*[/-]\s*(?P<m1d>{_M})|(?P<p3>từ|đến|giao|vào|hôm|dự kiến)\s+(?P<d2>{_D})\s*/\s*(?P<m2d>{_M}))"
    rf"(?:\s*[-–]\s*(?:ngày\s+)?(?P<d3>{_D})\s*/\s*(?P<m3d>{_M}))?{_NO_UNIT}{_END}"
    rf"|\b(?:tháng\s+(?P<my1>{_M})\s*[/.-]\s*|(?P<my2>{_M})\s*/\s*|năm\s+)(?P<my_y>{_Y}){_END}"
    rf"|\b(?P<h24>24\s*/\s*7)\b",
    re.IGNORECASE,
)

# 3) Tổng đài & SĐT VNPost: 1900-545481, 1900 54 54 81, (+84) 24..., 024 3768 9363, 0912.345.678
PHONE_RE = re.compile(
    rf"(?<![0-9.,+])(?:\(?\+[0-9]+\)?|\(0[0-9]+\)|\b0[0-9]+|\b1[89]00)"
    rf"(?:[\s.-][0-9]+){{1,4}}(?![.,]?[0-9])(?!\s*(?:{_UNIT_PAT}){_END})",
    re.IGNORECASE,
)

# 4) Kích thước (30x20x10cm -> nhân), khoảng (- -> đến) và nấc cước/phân số (50.000 đồng/kg, 2/3 -> trên)
OP_RE = re.compile(
    rf"(?<=[0-9])\s*([x×])\s*(?=[0-9]+(?:[.,][0-9]+)?(?:\s*[x×]\s*[0-9]+(?:[.,][0-9]+)?)*(?:\s*(?:cm|mm|m)[23²³]?)?{_END})"
    rf"|([0-9](?:\s*(?:{_UNIT_PAT}|giờ|phút))?)\s*[-–]\s*(?=[0-9]|ngày\b|thứ\b|chủ nhật\b)"
    rf"|([0-9]\s*(?:{_UNIT_PAT}))\s*/\s*(?:({_UNIT_PAT}){_END}|(?=\w))"
    rf"|(?<=[0-9])\s*/\s*(?=[0-9])",
    re.IGNORECASE,
)

# 5) Token số + đơn vị đo, tiền cách khoảng (100 000 đồng), số >= 5 chữ số và mã vận đơn / tên dịch vụ gắn số
TOKEN_RE = re.compile(
    rf"(?<![A-Za-zĐđ0-9.,])(\+)?(?:"
    rf"(?P<num>[0-9]{{1,3}}(?:\s[0-9]{{3}})+(?=\s*(?:{_UNIT_PAT}){_END})|[0-9]+(?:[.,][0-9]+)*)"
    rf"(?:\s*(?P<unit>{_UNIT_PAT}))?"
    rf"|(?P<code>(?=[A-Za-zĐđ0-9]*[A-Za-zĐđ])(?=[A-Za-zĐđ0-9]*[0-9])[A-Za-zĐđ0-9]+)"
    r")(?=$|[\s.,;:!?/)\]}'\"”’…–-])",
    re.IGNORECASE,
)
_NUM_GRP_RE = re.compile(r"[0-9]+")
_TRACKING_RE = re.compile(r"^([A-Z]{2,3})([0-9]{9})([A-Z]{2})$")
_HUNDRED_ZERO_RE = re.compile(r"\b(nghìn|triệu|tỷ) lẻ (?=mười\b|\S+ mươi\b)")


# --- Các hàm nhánh hỗ trợ ---
def _num_vi(n: int) -> str:
    """Đọc số nguyên tiếng Việt chuẩn (sửa 'hai nghìn lẻ hai mươi sáu' thành 'hai nghìn không trăm hai mươi sáu')."""
    return _HUNDRED_ZERO_RE.sub(r"\1 không trăm ", num2words(n, lang="vi"))


def _read_digits(tok: str) -> str:
    """Đọc từng chữ số từ trái sang phải (vd: 12345 -> 'một hai ba bốn năm')."""
    return " ".join(DIGITS_VI.get(c, c) for c in tok)


def _read_long_digits(tok: str) -> str:
    """Đọc dãy số: < 8 số đọc liền; >= 8 số (SĐT, tổng đài 1900, CCCD) ngắt nhịp bằng dấu phẩy."""
    n = len(tok)
    if n < 8:
        return _read_digits(tok)
    if n == 10 and tok.startswith(("1800", "1900")):
        groups: tuple[str, ...] = (tok[:4], tok[4:6], tok[6:8], tok[8:])
    elif n in (8, 10, 11):
        groups = (tok[:4], tok[4:]) if n == 8 else (tok[:4], tok[4:7], tok[7:])
    else:
        groups = tuple(tok[i : i + 3] for i in range(0, n, 3))
    return ", ".join(_read_digits(g) for g in groups)


def _format_dm_range(m: re.Match[str], prep: str) -> str:
    """Định dạng ngày/tháng có từ dẫn ('ngày 12-5', 'giao 12/5', 'từ 1/5 - 3/5')."""
    d = int(m.group("d1") or m.group("d2"))
    mon = int(m.group("m1d") or m.group("m2d"))
    pre = "" if prep.lower() == "ngày" else f"{prep} "
    base = f"{pre}ngày {d} tháng {mon}"
    if d3 := m.group("d3"):
        return f"{base} đến ngày {int(d3)} tháng {int(m.group('m3d'))}"
    return base


def _format_date_time(m: re.Match[str]) -> str:
    """Chuẩn hóa giờ (7h30p, 7h5, 07:30), ngày/khoảng ngày, tháng/năm và 24/7."""
    if m.group("h24"):
        return "hai tư trên bảy"
    if (h := m.group("h")) is not None:
        m_int = int(m.group("m1") or m.group("m2"))
        return f"{int(h)} giờ" if m_int == 0 else f"{int(h)} giờ {'không ' if m_int < 10 else ''}{m_int}"
    if d := m.group("d"):
        return f"ngày {int(d)} tháng {int(m.group('mon'))} năm {_num_vi(int(m.group('y')))}"
    if p1 := m.group("p1"):
        pre = "" if p1.lower() == "ngày" else f"{p1} "
        return f"{pre}ngày {int(m.group('rd1'))} đến ngày {int(m.group('rd2'))} tháng {int(m.group('rm'))}"
    if prep := (m.group("p2") or m.group("p3")):
        return _format_dm_range(m, prep)
    my_m = m.group("my1") or m.group("my2")
    return (f"tháng {int(my_m)} " if my_m else "") + f"năm {_num_vi(int(m.group('my_y')))}"


def _format_phone(m: re.Match[str]) -> str:
    """Đọc từng chữ số (ngắt nhịp theo cụm cho >= 8 số) với SĐT, mã vùng quốc tế và tổng đài 1800/1900."""
    raw = m.group(0)
    groups = _NUM_GRP_RE.findall(raw)
    total = sum(len(g) for g in groups)
    if total < 5:
        return raw
    sep = ", " if total >= 8 else " "
    return ("cộng " if "+" in raw else "") + sep.join(_read_digits(g) for g in groups)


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
    """Kiểm tra số phân tách hàng nghìn (vd: 25.000, 1.000.000, 15,000, 25,000 đồng)."""
    if "." in tok and "," in tok:
        return False
    sep = "." if "." in tok else ","
    parts = tok.split(sep)
    return (
        not parts[0].startswith("0")
        and len(parts[0]) <= 3
        and all(len(p) == 3 for p in parts[1:])
        and (
            sep == "."
            or len(parts) >= 3
            or parts[-1] == "000"
            or unit in (" đồng", " nghìn", " triệu", " tỷ", " đô la mỹ")
        )
    )


def _read_dec(left: str, right: str) -> str:
    """Đọc số thập phân (giữ các số 0 ngay sau dấu phẩy, vd: 2.05 -> 'hai phẩy không năm')."""
    dec_val = right.lstrip("0")
    zeros = "không " * (len(right) - len(dec_val))
    return f"{_num_vi(int(left))} phẩy {zeros + _num_vi(int(dec_val)) if dec_val else zeros.strip()}"


def _read_code(code: str) -> str:
    """Đọc mã vận đơn VNPost chuẩn S10 (ngắt nhịp 5 cụm), mã in hoa hoặc tên dịch vụ gắn số."""
    upper = code.upper()
    if tm := _TRACKING_RE.match(upper):
        p1, num9, p2 = tm.groups()
        groups = (p1, num9[:3], num9[3:6], num9[6:], p2)
        return ", ".join(" ".join(_ALNUM_VI[c] for c in g) for g in groups)
    if code.isupper() or sum(c.isdigit() for c in code) >= 5:
        return " ".join(_ALNUM_VI[c] for c in upper if c in _ALNUM_VI)
    return " ".join(_NUM_GRP_RE.sub(lambda d: f" {_num_vi(int(d.group(0)))} ", code).split())


def _read_token(m: re.Match[str]) -> str:
    """Đọc token số, đơn vị bưu chính, thuật ngữ 5G/4K, mã vận đơn hoặc số thập phân."""
    if code := m.group("code"):
        return _read_code(code)
    plus = "cộng " if m.group(1) else ""
    num = "".join(m.group("num").split())
    raw_unit = m.group("unit") or ""
    if num.isdigit() and len(num) == 1 and raw_unit in ("G", "K") and " " not in m.group(0):
        return f"{plus}{_num_vi(int(num))} {LETTERS_VI[raw_unit]}"
    unit = f" {UNITS_VI[raw_unit.lower()]}" if raw_unit else ""
    if num.isdigit():
        if plus or (num.startswith("0") and len(num) > 1) or (len(num) > 4 and not unit):
            return plus + _read_long_digits(num) + unit
        return plus + _num_vi(int(num)) + unit
    if _is_thousands(num, unit):
        return plus + _num_vi(int(num.replace(".", "").replace(",", ""))) + unit
    if num.count(".") + num.count(",") == 1:
        return plus + _read_dec(*num.split("." if "." in num else ",")) + unit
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
    if max_len <= 0:
        raise ValueError("limit phải lớn hơn 0.")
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
TABLE_NOTE = "Bảng thông tin chi tiết đã được hiển thị trên màn hình."
CHART_NOTE = "Biểu đồ chi tiết đã được hiển thị trên màn hình."
IMAGE_NOTE = "Hình ảnh minh họa đã được hiển thị trên màn hình."
_IMAGE_MD_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_SENT_SPLIT_RE = re.compile(
    r"(?<!\b[Tt][PpXxTt]\.)"                     # Tránh cắt nhầm tại TP., TX., TT.
    r"(?<!\b[A-Z]\.)(?<!\bv\.v\.)(?<!\.\.)"      # Tránh cắt nhầm tại tên viết tắt, "v.v." và "..."
    r"(?<!\b[0-9]\.)(?<!\b[0-9]{2}\.)"           # Tránh cắt nhầm tại số thứ tự danh sách (1., 2., 10.)
    r"(?<=[.!?…])\s+|\n+"                        # Cắt câu khi gặp dấu kết câu + khoảng trắng hoặc xuống dòng
)


class TTSStreamer:
    """Bộ tách câu và chuẩn hóa luồng văn bản thoại từ LLM sang TTS theo thời gian thực."""

    def __init__(self, min_chars: int | None = None) -> None:
        self.min_chars = min_chars if min_chars is not None else settings.tts_min_chars
        self.buf = ""
        self.hold = ""
        self._in_code_block = False
        self._noted: set[str] = set()

    @staticmethod
    def _format(sentences: list[str]) -> list[str]:
        return [chunk for s in sentences for chunk in split_tts(normalize_tts(s))]

    @staticmethod
    def _is_table_line(text: str) -> bool:
        s = text.strip()
        return "|" in s and bool(s.startswith("|") or s.endswith("|") or _TABLE_DIV_RE.search(s))

    def _emit_note(self, kind: str, note: str, out: list[str]) -> None:
        if kind in self._noted:
            return
        self._noted.add(kind)
        if self.hold:
            out.append(self.hold)
            self.hold = ""
        out.append(note)

    def _handle_block(self, text: str, out: list[str]) -> bool:
        stripped = text.strip()
        if self._in_code_block:
            if "```" in stripped:
                self._in_code_block = False
            return True
        if stripped.startswith("```"):
            self._emit_note("chart", CHART_NOTE, out)
            if stripped.count("```") == 1:
                self._in_code_block = True
            return True
        if self._is_table_line(stripped):
            self._emit_note("table", TABLE_NOTE, out)
            return True
        return False

    def _emit(self, text: str, out: list[str], end: bool = False) -> None:
        if self._handle_block(text, out):
            return
        has_image = bool(_IMAGE_MD_RE.search(text))
        cleaned = clean_md(text)
        if any(c.isalnum() for c in cleaned):
            if self.hold:
                cleaned, self.hold = f"{self.hold} {cleaned}", ""
            if not end and len(cleaned) < self.min_chars:
                self.hold = cleaned
            else:
                out.append(cleaned)
        if has_image:
            self._emit_note("image", IMAGE_NOTE, out)

    def flush(self) -> list[str]:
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
        if not delta:
            return []
        self.buf += delta
        out: list[str] = []
        parts = _SENT_SPLIT_RE.split(self.buf)
        if len(parts) > 1:
            for part in parts[:-1]:
                self._emit(part, out)
            self.buf = parts[-1]
        return self._format(out)
