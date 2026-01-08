import streamlit as st
import requests
import time
import base64

st.set_page_config(page_title="Голосовой ассистент")
st.title("🎤 Джон на проводе")

#Информация о системе 
with st.sidebar:
    st.header("системная информация")
    st.info("""
    **Компоненты:**
    - STT: Whisper Small
    - LLM: Mistral-7B
    - Сервер: FastAPI
    """)

# Основной интерфейс
st.write("Нажмите и говорите, затем отпустите для обработки")

# Запись аудио
audio = st.audio_input("Запись голоса")

if audio:
    #Отображаем статус 
    status = st.empty()
    status.info("⏳ Обрабатываю аудио...")

    # 1. Отправляем на сервер
    wav_bytes = audio.read()
    try:
        response = requests.post(
            "http://localhost:8000/stt",
             files={"file": ("speech.wav", wav_bytes, "audio/wav")}
        )

        if response.status_code == 200:
            data = response.json()
            
            # Очищаем статус
            status.empty()
        
            # Создаем две колонки для отображения
            col1, col2 = st.columns(2)
            with col1:

                st.subheader("🎙️ Распознанная речь (STT)")
                st.text_area("Распознано:", data.get('stt_text', ''), height=100)
            with col2:
                st.subheader("🤖 LLM Ответ")
                st.text_area("Ответ:", data.get('llm_answer', ''), height=100)

            # Разделитель 
            st.divider()

            # Основной ответ

            st.success(f"💬 {data.get('llm_answer', data.get('stt_text', 'Нет ответа'))}")

            with st.expander("Техническая информация"):
                st.json(data)
            
        else:
            st.error(f"Ошибка сервера: {response.status_code}")
    
    except Exception as e:
        st.error(f"Ошибка подключения: {str(e)}")

else:
    st.info("🎤 Нажмите на микрофон, чтобы начать запись")

with st.expander("ℹ️ Инструкция"):
    st.markdown("1. Нажмите микрофон и говорите\n2. Отпустите - аудио отправится\n3. Получите ответ")