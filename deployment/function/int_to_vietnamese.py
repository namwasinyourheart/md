# Cập nhật: cho phép tùy chọn cách đọc chữ "4" ở hàng đơn vị:
# - four_read="auto" (mặc định): đọc "tư" khi hàng chục >= 2, ngược lại "bốn"
# - four_read="tu": luôn đọc "tư" ở hàng đơn vị
# - four_read="bon": luôn đọc "bốn" ở hàng đơn vị
def number_to_vietnamese(n, zero_read="lẻ", four_read="auto"):
    units = ["", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
    tens_words = ["", "mười", "hai mươi", "ba mươi", "bốn mươi", "năm mươi",
                  "sáu mươi", "bảy mươi", "tám mươi", "chín mươi"]
    scales = ["", "nghìn", "triệu", "tỷ", "nghìn tỷ", "triệu tỷ", "tỷ tỷ"]

    def read_three_digits(num, is_first_group=False, always_read_zero=False):
        hundred = num // 100
        ten = (num % 100) // 10
        one = num % 10
        parts = []

        # Hàng trăm
        if hundred > 0:
            parts.append(units[hundred] + " trăm")
        elif (always_read_zero and num >= 100) or (not is_first_group and num != 0):
            parts.append("không trăm")

        # Hàng chục
        if ten > 1:
            parts.append(tens_words[ten])
        elif ten == 1:
            parts.append("mười")
        else:  # ten == 0
            if one > 0 and (hundred > 0 or not is_first_group):
                parts.append(zero_read)

        # Hàng đơn vị
        if one > 0:
            # chọn đọc "4" theo chế độ four_read
            def read_four(current_ten):
                if four_read == "auto":
                    return "tư" if current_ten >= 2 else "bốn"
                elif four_read == "tư":
                    return "tư"
                else:
                    return "bốn"

            if ten == 0 or ten == 1:
                if one == 5 and ten > 0:
                    parts.append("lăm")
                else:
                    # mặc định lấy từ units (bốn) cho trường hợp ten==0 hoặc ten==1,
                    # nhưng nếu user yêu cầu four_read="tu", cho phép đọc "tư"
                    if one == 4:
                        parts.append(read_four(ten))
                    else:
                        parts.append(units[one])
            else:
                # ten >= 2: xử lý mốt/tư/lăm theo quy tắc
                if one == 1:
                    parts.append("mốt")
                elif one == 4:
                    parts.append(read_four(ten))
                elif one == 5:
                    parts.append("lăm")
                else:
                    parts.append(units[one])

        return " ".join(parts)

    if n == 0:
        return ["không", "không"]

    s = str(n)
    groups = []
    while s:
        groups.insert(0, int(s[-3:]))
        s = s[:-3]

    group_len = len(groups)

    # Full version: includes all zero scales
    full_words = []
    for idx, g in enumerate(groups):
        is_first_group = (idx == 0)
        scale = scales[group_len - idx - 1]
        if g != 0:
            group_words = read_three_digits(g, is_first_group, always_read_zero=True)
            if group_words:
                full_words.append(group_words)
                if scale:
                    full_words.append(scale)
        elif scale:  # g == 0 but has scale
            full_words.append(f"không {scale}")
    full_version = " ".join(full_words).strip()

    # Short version: skip zero scales (original behavior)
    short_words = []
    for idx, g in enumerate(groups):
        is_first_group = (idx == 0)
        if g != 0:
            group_words = read_three_digits(g, is_first_group, always_read_zero=False)
            if group_words:
                short_words.append(group_words)
                scale = scales[group_len - idx - 1]
                if scale:
                    short_words.append(scale)
    short_version = " ".join(short_words).strip()

    return [full_version, short_version]


# ---------- Test cases cho việc đọc "4" (auto/tu/bon) ----------
def run_four_tests():
    cases = [
        # đơn vị
        (4, "bốn", "tư", "bốn"),          # 4: auto->bốn, tu->tư, bon->bốn
        (14, "mười bốn", "mười bốn", "mười bốn"),  # 14: luôn 'bốn' (ten==1)
        (24, "hai mươi tư", "hai mươi tư", "hai mươi bốn"),  # 24: tens>=2 -> auto tư; bon forces bốn

        # nhóm 3 chữ số
        (104, "một trăm lẻ bốn", "một trăm lẻ tư", "một trăm lẻ bốn"),
        (304, "ba trăm lẻ bốn", "ba trăm lẻ tư", "ba trăm lẻ bốn"),
        (324, "ba trăm hai mươi tư", "ba trăm hai mươi tư", "ba trăm hai mươi bốn"),

        # nghìn / triệu
        (1004, "một nghìn không trăm lẻ bốn", "một nghìn không trăm lẻ tư", "một nghìn không trăm lẻ bốn"),
        (1204, "một nghìn hai trăm lẻ bốn", "một nghìn hai trăm lẻ tư", "một nghìn hai trăm lẻ bốn"),
        (678934, "sáu trăm bảy mươi tám nghìn chín trăm ba mươi tư",  # auto tư
         "sáu trăm bảy mươi tám nghìn chín trăm ba mươi tư",
         "sáu trăm bảy mươi tám nghìn chín trăm ba mươi bốn"),

        # lớn hơn
        (1000004, "một triệu không trăm lẻ bốn", "một triệu không trăm lẻ tư", "một triệu không trăm lẻ bốn"),
    ]

    for item in cases:
        num = item[0]
        expect_auto = item[1]
        expect_tu = item[2]
        expect_bon = item[3]
        got_auto = number_to_vietnamese(num, zero_read="lẻ", four_read="auto")
        got_tu = number_to_vietnamese(num, zero_read="lẻ", four_read="tu")
        got_bon = number_to_vietnamese(num, zero_read="lẻ", four_read="bon")
        # Compare short versions (index 1)
        print(f"{num} -> auto: {got_auto[1]}  | expected: {expect_auto}  | {'PASS' if got_auto[1]==expect_auto else 'FAIL'}")
        print(f"{num} -> tu:   {got_tu[1]}  | expected: {expect_tu}  | {'PASS' if got_tu[1]==expect_tu else 'FAIL'}")
        print(f"{num} -> bon:  {got_bon[1]}  | expected: {expect_bon}  | {'PASS' if got_bon[1]==expect_bon else 'FAIL'}")
        print()

# run_four_tests()


if __name__ == "__main__":
    number = 1011000094
    full, short = number_to_vietnamese(number, zero_read="lẻ", four_read="auto")
    print(f"Số: {number}")
    print(f"Full:  {full}")
    print(f"Short: {short}")
