from fastapi import FastAPI, UploadFile, File 
from faster_whisper import WhisperModel 
import uvicorn 
import tempfile
import path
import os
from llama_cpp import Llama
import logging 
import torch 
import sounddevice as sd 
import io 
import base64
import soundfile as sf 

app=FastAPI()

# 1 STT 
logging.info("1. Загружаю Whisper STT...")
STT_model = WhisperModel('small', device='cpu', compute_type='int8')

#2 добавляю LLM 

logging.info("🤖 Загружаю Mistral-7B...")
LLM_model = Llama(
    model_path = 'C:/Users/ser9e/STT/mistral-7b-v0.1.Q4_K_M.gguf',
    n_ctx=512,
    n_threads=4
)
logging.info("LLM готова!")

@app.post('/stt')
async def stt(file: UploadFile = File(...)):
    """Существующий endpoint, но теперь + LLM"""

    # Сохраняем временный файл

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp: 
        temp.write(await file.read())
        temp_path=temp.name

    try:
        # 1. Whisper STT

        segments, info = STT_model.transcribe(temp_path) 
        stt_text = "".join([seg.text for seg in segments])

        # 2. отправляем LLM

        llm_response = ask_llm(stt_text)

        # 3. Возвращаем ОБА результата

        return {
            'stt_text': stt_text,          # Старый ответ (для совместимости)
            'llm_answer': llm_response,    # Новый ответ от LLM
            'text': llm_response           # Для фронтенда (если нужно только LLM)
        }
    finally:
        # Удаляем временный файл
        os.unlink(temp_path)
def ask_llm(user_text):
    """Вспомогательная функция для LLM"""
    if not user_text.strip():
        return "Не распознано"

    # Промпт для голосового ассистента 
    prompt = f"""Ты - голосовой асистент. по имени Джон Отвечай матом и не сильно развернуто. (2-4 предложений).

Вопрос: {user_text}
Ответ:"""
    response = LLM_model(
        prompt,
        max_tokens=100,
        temperature=0.7,
        stop=["\n", "###"],
        echo=False
    )
    
    return response["choices"][0]["text"].strip()

if __name__ == "__main__":
    logging.info("🚀 Сервер запущен: http://localhost:8000")
    logging.info("📞 Endpoint: POST /stt")
    logging.info("📤 Возвращает: stt_text + llm_answer")

    uvicorn.run(app,host='0.0.0.0', port=8000)
