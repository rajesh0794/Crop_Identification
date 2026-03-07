import os
import gradio as gr
from dotenv import load_dotenv
from PIL import Image
import hashlib
import traceback
from google import genai
import io
import base64
import requests
# ===============================
# LOAD ENV
# ===============================
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ===============================
# CACHE
# ===============================
crop_cache = {}

def get_hash(image_bytes):
    return hashlib.md5(image_bytes).hexdigest()

# ===============================
# IDENTIFY CROP
# ===============================
def identify_crop(image_file, crop_state):

    if image_file is None:
        return "❌ Please upload a crop image.", crop_state

    try:
        img = Image.open(image_file)

        if img.mode != "RGB":
            img = img.convert("RGB")

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG")
        image_bytes = buffer.getvalue()

        image_base64 = base64.b64encode(image_bytes).decode()

        url = "https://generativelanguage.googleapis.com/v1/models/gemini-1.5-flash-002:generateContent"

        headers = {
            "Content-Type": "application/json"
        }

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": "You are an expert agricultural scientist. Identify this crop briefly."},
                        {
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": image_base64
                            }
                        }
                    ]
                }
            ]
        }

        response = requests.post(
            url,
            headers=headers,
            params={"key": os.getenv("GEMINI_API_KEY")},
            json=payload
        )

        data = response.json()

        if "candidates" in data:
            result = data["candidates"][0]["content"]["parts"][0]["text"]
            return f"🌾 Crop Identification:\n\n{result}", result
        else:
            return f"Gemini Error:\n{data}", crop_state

    except Exception as e:
        return str(e), crop_state


# ===============================
# CHATBOT
# ===============================
def ask_chatbot(message, crop_state):

    if not crop_state:
        return "⚠️ Please upload and identify a crop image first."

    try:
        url = "https://generativelanguage.googleapis.com/v1/models/gemini-2.0-flash:generateContent"

        headers = {
            "Content-Type": "application/json"
        }

        prompt = f"""
You are a professional farming advisor.
Give direct, practical agricultural advice.

Crop Information:
{crop_state}

User Question:
{message}
"""

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ]
        }

        response = requests.post(
            url,
            headers=headers,
            params={"key": os.getenv("GEMINI_API_KEY")},
            json=payload
        )

        return response.json()["candidates"][0]["content"]["parts"][0]["text"]

    except Exception as e:
        return str(e)


# ===============================
# CHAT UI
# ===============================
def chat_ui(message, history, crop_state):

    if history is None:
        history = []

    if not message:
        return history, "", crop_state

    reply = ask_chatbot(message, crop_state)

    history.append([message, reply])

    return history, "", crop_state


# ===============================
# UI
# ===============================
with gr.Blocks(title="Crop Prediction - Gemini") as demo:

    gr.Markdown("# 🌾 Smart Crop Identification & Farming Assistant (Gemini)")

    crop_state = gr.State(None)

    with gr.Row():

        with gr.Column():
            image_input = gr.Image(type="filepath", label="Upload Crop Image")
            identify_btn = gr.Button("🔍 Identify Crop")
            image_output = gr.Textbox(lines=10, label="Result")

        with gr.Column():
            chatbot = gr.Chatbot(height=400)
            msg = gr.Textbox(placeholder="Ask about soil, disease...")
            send = gr.Button("Send")

    identify_btn.click(
        identify_crop,
        [image_input, crop_state],
        [image_output, crop_state]
    )

    send.click(
        chat_ui,
        [msg, chatbot, crop_state],
        [chatbot, msg, crop_state]
    )

    msg.submit(
        chat_ui,
        [msg, chatbot, crop_state],
        [chatbot, msg, crop_state]
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        pwa=True
    )