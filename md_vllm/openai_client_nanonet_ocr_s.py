from openai import OpenAI
import base64

client = OpenAI(
    api_key="123", 
    # base_url="https://ownisnnxnsmzmmmsmxmsbzusidkwnx--nanonets--nanonets-ocr-s-serve.modal.run/v1"
    # base_url="https://ownisnnxnsmzmmmsmxmsbzusidkwnx--deepseek-ai--deepseek-oc-605f32.modal.run/v1"
    # base_url="https://minhnguyen920415--zai-org--glm-ocr-serve.modal.run/v1"
    base_url = "https://bdoeebdis--nanonets--nanonets-ocr-s-serve.modal.run/v1"
)

# model = 'deepseek-ai/DeepSeek-OCR-2' #"nanonets/Nanonets-OCR-s"
# model = 'zai-org/GLM-OCR'
model = 'nanonets/Nanonets-OCR-s'

import requests

def encode_image(image_path):
    if image_path.startswith("http"):
        response = requests.get(image_path)
        return base64.b64encode(response.content).decode("utf-8")
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def ocr_page_with_nanonets_s(img_base64):
    response = client.chat.completions.create(
        model=model,
        # messages=[
        #     {
        #         "role": "user",
        #         "content": [
        #             {
        #                 "type": "image_url",
        #                 "image_url": {"url": f"data:image/png;base64,{img_base64}"},
        #             },
        #             {
        #                 "type": "text",
        #                 "text": "Describe this image",
        #             },
        #         ],
        #     }
        # ],

        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://cdnphoto.dantri.com.vn/H0h69ztGfCi49RFVHqVmle0GIYA=/thumb_w/1020/2026/01/30/dong-y-cat-de-lam-du-an-thoat-nuoc-163-ty-dong-o-ha-noi-1769748177900.jpg"}
                    },
                    {
                        "type": "text",
                        "text": "Describe this image"
                    }
                ]
            }
        ],

        # messages=[
        #     {
        #         "role": "user",
        #         "content": [
        #             {
        #                 "type": "text",
        #                 "text": "Việt Nam có bao nhiêu tỉnh thành?",
        #             },
        #         ],
        #     }
        # ],
        temperature=0.0,
        # max_tokens=15000
    )
    return response.choices[0].message.content

# test_img_path = "C:/Users/NamFam/Downloads/hard_ocr.jpg"
test_img_path = "https://cdnphoto.dantri.com.vn/H0h69ztGfCi49RFVHqVmle0GIYA=/thumb_w/1020/2026/01/30/dong-y-cat-de-lam-du-an-thoat-nuoc-163-ty-dong-o-ha-noi-1769748177900.jpg"
img_base64 = encode_image(test_img_path)
print(ocr_page_with_nanonets_s(img_base64))



# curl --location 'https://thefearlessflounder--qwen2-5-3b-instruct-serve.modal.run/v1/chat/completions' \
# --header 'Content-Type: application/json' \
# --data '{
# 		"model": "Qwen/Qwen2.5-3B-Instruct",
# 		"messages": [
# 			{
# 				"role": "user",
# 				"content": [
# 					{
# 						"type": "text",
# 						"text": "What is the capital of Vietnam?"
# 					}
# 				]
# 			}
# 		]
# 	}'