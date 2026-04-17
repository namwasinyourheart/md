import re

def format_with_commas(n: int) -> str:
    return f"{n:,}"

def vietnamese_to_int(text: str) -> list[int | str] | None:
    """
    Parse Vietnamese number words -> integer.

    Fixes:
    - "tỷ" là mốc top-level: phần trước tỷ được parse như một số < 1 tỷ rồi mới * 1e9
    - không ghép scale sai kiểu nhân nối lộn xộn
    - token lạ / cấu trúc sai -> None
    """

    if not text or not text.strip():
        return None

    typo_map = {
        "ninh": "linh",
        "nẻ": "lẻ",
        "mưoi": "mươi",
    }

    units_map = {
        "không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3,
        "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6,
        "bảy": 7, "tám": 8, "chín": 9,
    }

    scales_map = {
        "nghìn": 10**3,
        "ngàn": 10**3,
        "triệu": 10**6,
    }

    def normalize_tokens(s: str) -> list[str]:
        raw = re.findall(r"[^\W\d_]+", s.lower(), flags=re.UNICODE)
        return [typo_map.get(tok, tok) for tok in raw]

    def parse_0_999(tokens: list[str]) -> int | None:
        """
        Parse một cụm số thông thường:
        - không
        - năm
        - mười hai
        - hai mươi ba
        - một trăm linh năm
        - không trăm ba mươi
        """
        if not tokens:
            return None

        i = 0
        n = len(tokens)
        value = 0
        had_hundred = False
        had_le = False

        # Hàng trăm
        if i < n:
            t = tokens[i]
            if t == "không" and i + 1 < n and tokens[i + 1] == "trăm":
                had_hundred = True
                i += 2
            elif t in units_map and i + 1 < n and tokens[i + 1] == "trăm":
                value += units_map[t] * 100
                had_hundred = True
                i += 2
            elif t == "trăm":
                value += 100
                had_hundred = True
                i += 1
            elif t == "không" and n == 1:
                return 0

        # Lẻ / linh
        if i < n and tokens[i] in ("lẻ", "linh"):
            had_le = True
            i += 1

        # Nếu có "lẻ/linh" thì phần còn lại chỉ được là 1 chữ số đơn vị.
        if had_le:
            if i == n - 1 and tokens[i] in units_map and (had_hundred or value > 0):
                return value + units_map[tokens[i]]
            return None

        # Đã hết token sau phần trăm
        if i >= n:
            return value

        t = tokens[i]

        # Mười
        if t == "mười":
            value += 10
            i += 1
            if i < n and tokens[i] in units_map:
                value += units_map[tokens[i]]
                i += 1
            return value if i == n else None

        # x mươi
        if t in units_map and i + 1 < n and tokens[i + 1] == "mươi":
            value += units_map[t] * 10
            i += 2
            if i < n and tokens[i] in units_map:
                value += units_map[tokens[i]]
                i += 1
            return value if i == n else None

        # mươi
        if t == "mươi":
            value += 10
            i += 1
            if i < n and tokens[i] in units_map:
                value += units_map[tokens[i]]
                i += 1
            return value if i == n else None

        # Đơn vị trần
        if t in units_map and not had_hundred and value == 0 and i == n - 1:
            return units_map[t]

        return None

    def parse_under_billion(tokens: list[str], allow_leading_zero_scales: bool = False) -> int | None:
        """
        Parse số dưới 1 tỷ:
        - cho phép chuỗi như:
          "mười hai triệu bốn trăm ngàn"
          "hai mươi ba triệu hai trăm ngàn không trăm ba mươi"
        - scale phải đi theo thứ tự giảm dần: triệu -> nghìn
        """
        if not tokens:
            return None

        subtotal = 0
        current: list[str] = []
        last_scale_exp = 10**18  # để kiểm tra thứ tự scale giảm dần

        i = 0
        while i < len(tokens):
            t = tokens[i]

            if t in scales_map:
                if not current:
                    return None

                group = parse_0_999(current)
                if group is None:
                    return None

                if group == 0 and subtotal == 0 and not allow_leading_zero_scales:
                    return None

                exp = scales_map[t]
                if exp >= last_scale_exp:
                    return None

                subtotal += group * exp
                current = []
                last_scale_exp = exp
                i += 1
                continue

            current.append(t)
            i += 1

        if current:
            group = parse_0_999(current)
            if group is None:
                return None
            subtotal += group

        return subtotal

    tokens = normalize_tokens(text)
    if not tokens:
        return None

    # "tỷ" là mốc top-level: chỉ cho phép tối đa 1 lần
    ty_count = tokens.count("tỷ")
    if ty_count > 1:
        return None

    if ty_count == 0:
        result = parse_under_billion(tokens)
        if result is None:
            return None

        return [result, format_with_commas(result)]

    idx = tokens.index("tỷ")
    left = tokens[:idx]
    right = tokens[idx + 1 :]

    if not left:
        return None

    left_val = parse_under_billion(left)
    if left_val is None:
        return None

    right_val = parse_under_billion(right, allow_leading_zero_scales=True) if right else 0
    if right_val is None:
        return None

    result = left_val * (10**9) + right_val

    return [result, format_with_commas(result)]




if __name__ == "__main__":
    text = "năm trăm mười hai triệu bốn trăm ngàn tỷ hai mươi ba triệu hai trăm ngàn không trăm ba mươi"
    print(text)
    print(vietnamese_to_int(text))
    print("----------------")
    text = "hai triệu bốn trăm ngàn tỷ hai mươi ba triệu hai trăm ngàn không trăm ba mươi"
    print(text)
    print(vietnamese_to_int(text))


    text = "một tỷ Ba trăm linh bảy triệu không nghìn hai trăm sáu mươi hai"
    print(text)
    print(vietnamese_to_int(text))

    text = "một tỷ không triệu không nghìn hai trăm sáu mươi hai"
    print(text)
    print(vietnamese_to_int(text))


    text = "Ba trăm linh bảy triệu hai trăm sáu mươi hai"
    print(text)
    print(vietnamese_to_int(text))

    text = "một tỷ hai trăm sáu mươi hai"
    print(text)
    print(vietnamese_to_int(text))

    text = "ba nghìn hai trăm linh bảy"
    print(text)
    print(vietnamese_to_int(text))

    text = "mười một tỷ không triệu không trăm chín mươi ba nghìn"
    print(text)
    print(vietnamese_to_int(text))


    # 11.000.093.000₫ (Mười một tỷ, không triệu, không trăm chín mươi ba nghìn 