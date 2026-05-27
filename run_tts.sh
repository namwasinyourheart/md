text="Giá vàng đã trải qua một tuần biến động. Sáng 28/4, vàng miếng SJC được niêm yết ở ngưỡng 166,3-168,8 triệu đồng/lượng (mua vào - bán ra). Chênh lệch giá mua vào - bán ra là 2,5 triệu đồng/lượng. Tương tự, giá vàng nhẫn trơn đang được giao dịch tại 165,8-168,8 triệu đồng/lượng (mua vào - bán ra), giảm so với trước nghỉ lễ Giỗ tổ Hùng Vương. Chênh lệch giá mua vào - bán ra là 3 triệu đồng/lượng."

text="Giá vàng đã trải qua một tuần biến động. Sáng ngày hai mươi tám tháng tư, vàng miếng ét gi xê được niêm yết ở ngưỡng một trăm sáu mươi sáu phẩy ba đến một trăm sáu mươi tám phẩy tám triệu đồng trên lượng mua vào, bán ra."

text="Chênh lệch giá mua vào, bán ra là hai phẩy năm triệu đồng trên lượng. Tương tự, giá vàng nhẫn trơn đang được giao dịch tại một trăm sáu mươi lăm phẩy tám đến một trăm sáu mươi tám phẩy tám triệu đồng trên lượng mua vào, bán ra, giảm so với trước nghỉ lễ Giỗ tổ Hùng Vương. Chênh lệch giá mua vào, bán ra là ba triệu đồng trên lượng"

text="Giá vàng đã trải qua một tuần biến động. Sáng ngày hai mươi tám tháng tư, vàng miếng ét gi xê được niêm yết ở ngưỡng một trăm sáu mươi sáu phẩy ba đến một trăm sáu mươi tám phẩy tám triệu đồng trên lượng (mua vào, bán ra). Chênh lệch giá mua vào, bán ra là hai phẩy năm triệu đồng trên lượng. Tương tự, giá vàng nhẫn trơn đang được giao dịch tại một trăm sáu mươi lăm phẩy tám đến một trăm sáu mươi tám phẩy tám triệu đồng trên lượng (mua vào, bán ra), giảm so với trước nghỉ lễ Giỗ tổ Hùng Vương. Chênh lệch giá mua vào, bán ra là ba triệu đồng trên lượng"


text="Theo báo cáo của BofA do chuyên gia Michael Widmer dẫn dắt, dự báo đột phá này được xây dựng dựa trên tỷ lệ vàng trên bạc trong lịch sử. Hiện tại, tỷ lệ này ở mức năm mươi chín: một (cần năm mươi chín ounce bạc để mua một ounce vàng). Giả định giá vàng neo ở mức bốn nghìn ba trăm hai mươi USD trên ounce, nếu tỷ lệ thu hẹp về đáy năm hai nghìn không trăm mười một là ba mươi hai: một, giá bạc sẽ đạt một trăm ba mươi lăm đô la. Trong kịch bản cực đoan hơn, nếu thị trường lặp lại cú siết cung lịch sử năm một nghìn chín trăm tám mươi với tỷ lệ mười bốn giờ một phút, giá bạc có thể chạm ngưỡng ba trăm linh chín USD trên ounce. Dù mốc ba trăm linh chín đô la được xem là kịch bản căng thẳng, BofA vẫn khẳng định kim loại này sẽ vượt trội so với vàng trong năm nay nhờ đặc tính biến động mạnh. Thực tế, ngay đầu năm nay (hai mươi chín trên một), bạc từng lập đỉnh một trăm hai mươi mốt phẩy sáu mươi bảy đô la trước khi giảm giá. Động lực chính cho đà tăng này đến từ sự thiếu hụt mang tính cấu trúc. Theo The Silver Institute, năm hai nghìn không trăm hai mươi sáu đánh dấu năm thứ sáu liên tiếp thị trường rơi vào trạng thái thiếu hụt, ước tính khoảng sáu mươi bảy triệu ounce. Tổng mức thiếu hụt tích lũy trong năm năm qua đã vượt tám trăm triệu ounce, tương đương toàn bộ sản lượng khai thác toàn cầu trong một năm. Nguồn cung khai thác đang đối mặt với thách thức lớn do chất lượng quặng suy giảm, trong khi việc phát triển một dự án mỏ mới hiện nay có thể mất tới mười lăm năm. Rủi ro khan hiếm từng hiện hữu rõ rệt vào năm hai nghìn không trăm hai mươi lăm, khi tồn kho tại London giảm mạnh và lãi suất cho vay bạc vọt lên tới ba mươi chín phần trăm, một dấu hiệu cảnh báo đỏ về tình trạng cạn kiệt vật chất."


# curl -X 'POST' 'https://a1ca-64-176-222-188.ngrok-free.app/v1/audio/speech' \
#   -H 'accept: application/json' \
#   -H 'Content-Type: application/json' \
#   -d '{
#     "model":"openbmb/VoxCPM2",
#     "input":"'"$text"'",
#     "voice":"default",
#     "language": "vi"
#   }' \
#   --output audio.wav

# curl -X 'POST' 'https://a1ca-64-176-222-188.ngrok-free.app/v1/audio/speech' \
#   -H 'accept: application/json' \
#   -H 'Content-Type: application/json' \
#   -d '{
#     "model":"openbmb/VoxCPM2",
#     "input":"'"$text"'",
#     "voice":"default",
#     "ref_audio": "/media/nampv1/hdd/data/VoiceGarden/vbee/refined1/hn_male_manhdung_full_24k-st.mp3",
#     "ref_text": "Xin chào, tôi là VoiceGarden"
#   }' \
#   --output audio.wav


python openai_speech_client.py \
    --text "Chênh lệch giá mua vào, bán ra là hai phẩy năm triệu đồng trên lượng. Tương tự, giá vàng nhẫn trơn đang được giao dịch tại một trăm sáu mươi lăm phẩy tám đến một trăm sáu mươi tám phẩy tám triệu đồng trên lượng mua vào, bán ra, giảm so với trước nghỉ lễ Giỗ tổ Hùng Vương. Chênh lệch giá mua vào, bán ra là ba triệu đồng trên lượng" \
    --ref-audio "/media/nampv1/hdd/data/VoiceGarden/vbee/refined1/hn_male_manhdung_full_24k-st.mp3" \
    --output audio.wav

