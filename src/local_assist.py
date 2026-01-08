import vosk
import pyaudio
import json
import threading
import time
from faster_whisper import WhisperModel
from llama_cpp import Llama
import torch
import sounddevice as sd
import numpy as np
import tempfile
import os
import wave
import sys

class SimpleVoiceAssistant:
    def __init__(self):
        print("="*50)
        print("🤖 Ассистент Джони")
        print("="*50)

        # Настройки
        self.WAKE_WORD = "джонни"
        self.STOP_WORD = "отбой"
        self.SILENCE_TIMEOUT = 4.0
        self.COMMAND_TIMEOUT = 20.0
        self.MIN_AUDIO_LENGHT = 60
        self.SAMPLE_RATE = 16000
        
        
        # Состояние
        self.active = False
        self.running = True
        self.recording = False
        self.processing_command = False
        self.just_activated = False
        self.activation_time = 0
        
        # Буферы
        self.audio_buffer = []
        self.last_speech = 0
        
        # Аудио
        self.p = None
        self.stream = None
        self.recognizer = None
        
        # Загружаем модели
        self.load_models()
    
    def load_models(self):
        """Загрузка моделей"""
        print("\nЗагружаю модели...")
        
        # 1. Vosk для Wake word
        print("  1. Vosk...")
        try:
            # Проверяем путь к модели
            model_path = "vosk-model-small-ru"
            if os.path.exists("vosk-model-small-ru-0.22"):
                model_path = "vosk-model-small-ru-0.22"
            
            if not os.path.exists(model_path):
                print(f"❌ Папка {model_path} не найдена!")
                print("Скачайте: python -c \"import requests; import zipfile; url='https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip'; r=requests.get(url); open('v.zip','wb').write(r.content); zipfile.ZipFile('v.zip').extractall('.')\"")
                sys.exit(1)
            
            self.vosk_model = vosk.Model(model_path)
            self.recognizer = vosk.KaldiRecognizer(self.vosk_model, self.SAMPLE_RATE)
            print("     ✅ Vosk загружен")
        except Exception as e:
            print(f"     ❌ Ошибка Vosk: {e}")
            sys.exit(1)
        
        # 2. Whisper для команд
        print("  2. Whisper...")
        try:
            self.whisper = WhisperModel("small", device="cpu", compute_type="int8")
            print("     ✅ Whisper загружен")
        except Exception as e:
            print(f"     ❌ Ошибка Whisper: {e}")
            sys.exit(1)
        
        # 3. LLM
        print("  3. LLM...")
        try:
            # Проверяем разные имена файлов
            model_files = [
                "mistral-7b-instruct.Q4_K_M.gguf",
                "mistral.gguf",
                "mistral-7b-v0.1.Q4_K_M.gguf"
            ]
            
            model_path = None
            for f in model_files:
                if os.path.exists(f):
                    model_path = f
                    break
            
            if not model_path:
                print("     ❌ LLM модель не найдена!")
                print("     💡 Убедитесь что файл .gguf в папке")
                sys.exit(1)
            
            self.llm = Llama(
                model_path=model_path,
                n_ctx=512,
                n_threads=4,
                verbose=False
            )
            print(f"     ✅ LLM загружена: {model_path}")
        except Exception as e:
            print(f"     ❌ Ошибка LLM: {e}")
            sys.exit(1)
        
        # 4. TTS
        print("  4. TTS...")
        try:
            self.tts, _ = torch.hub.load(
                repo_or_dir='snakers4/silero-models',
                model='silero_tts',
                language='ru',
                speaker='v3_1_ru'
            )
            print("     ✅ TTS загружен")
        except Exception as e:
            print(f"     ⚠️  TTS не загружен: {e}")
            print("     (будет только текстовый вывод)")
            self.tts = None
        
        print("\n" + "="*50)
        print("✅ Все модели загружены!")
        print(f"📢 Скажите '{self.WAKE_WORD}' для активации")
        print(f"⏹️  Скажите '{self.STOP_WORD}' для остановки")
        print("="*50)
    
    def listen_loop(self):
        """Основной цикл прослушивания"""
        try:
            self.p = pyaudio.PyAudio()
            
            # Открываем поток
            self.stream = self.p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.SAMPLE_RATE,
                input=True,
                frames_per_buffer=4000
            )
            
            print("\n🎤 Микрофон включен")
            print("👂 Слушаю...")
            
            while self.running:
                try:
                    # Читаем данные с микрофона
                    data = self.stream.read(4000, exception_on_overflow=False)
                    
                    # Проверяем wake word
                    if self.recognizer.AcceptWaveform(data):
                        result = json.loads(self.recognizer.Result())
                        text = result.get("text", "").lower()
                        
                        if text:
                            self.process_text(text)
                    
                    # Если записываем команду - сохраняем аудио
                    if self.recording and not self.processing_command:
                        current_time = time.time()
                        # Пропускаем первые 2 секунды
                        if current_time - self.activation_time > 2.0:
                            self.audio_buffer.append(data)
                        # Сбрасываем флаг
                        if self.just_activated and current_time - self.activation_time > 1.5:
                            self.just_activated = False
                            print("✅ Готов принимать команду")
                        
                        # Проверяем молчание
                        if time.time() - self.last_speech > self.SILENCE_TIMEOUT:
                            print("\n⏰ Молчание - завершаю запись")
                            self.stop_recording()
                
                except Exception as e:
                    print(f"⚠️ Ошибка чтения: {e}")
                    time.sleep(0.1)
        
        except Exception as e:
            print(f"❌ Критическая ошибка: {e}")
        finally:
            self.cleanup_audio()
    
    def process_text(self, text):
        """Обработка распознанного текста"""
        if not text:
            return
        
        print(f"📝 Услышал: {text}")
        
        # Wake word
        if self.WAKE_WORD in text and not self.active and not self.processing_command:
            print("\n🚀 Активация!")
            self.just_activated = True
            self.activation_time = time.time()
            time.sleep(0.5)
            self.start_recording()
            self.speak("Слушаю вас")
        
        # Stop word
        elif self.STOP_WORD in text and self.active:
            print("\n⏹️ Стоп")
            self.stop_recording()
            self.speak("Выключаюсь")
        
        # Обновляем таймер речи
        elif self.recording:
            self.last_speech = time.time()
    
    def start_recording(self):
        """Начинает запись команды"""
        self.active = True
        self.recording = True
        self.audio_buffer = []
        self.last_speech = time.time()
        print("\n🎤 Говорите команду...")
    
    def stop_recording(self):
        """Останавливает запись"""
        if not self.recording:
            return
        
        self.recording = False
        
        if len(self.audio_buffer) > 10:  # Есть данные
            self.processing_command = True
            threading.Thread(target=self.process_command, daemon=True).start()
        else:
            print("❌ Слишком короткая запись")
            self.active = False
    
    def process_command(self):
        """Обработка записанной команды"""
        try:
            # Сохраняем аудио
            temp_path = self.save_audio()
            if not temp_path:
                return
            
            # Распознаем
            print("🔍 Распознаю команду...")
            segments, _ = self.whisper.transcribe(temp_path)
            command = "".join([seg.text for seg in segments]).strip()
            
            if not command:
                print('❌ Не распознано')
                self.speak("Не расслышал")
                return
            
            print(f"💬 Команда: {command}")
            
            # Генерируем ответ
            print("🤖 Думаю над ответом...")
            prompt = f"Вопрос: {command}\nКраткий ответ:"
            response = self.llm(prompt, max_tokens=100, temperature=0.7)
            answer = response['choices'][0]['text'].strip()
            
            print(f"📢 Ответ: {answer}")
            
            # Озвучиваем
            self.speak(answer)
            
        except Exception as e:
            print(f"❌ Ошибка обработки: {e}")
            self.speak("Ошибка обработки")
        
        finally:
            # Очистка
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
            
            self.active = False
            self.processing_command = False
            print("\n👂 Ожидаю 'джонни'...")
    
    def save_audio(self):
        """Сохраняет аудиобуфер в файл"""
        if not self.audio_buffer:
            return None
        
        try:
            # Создаем временный файл
            fd, path = tempfile.mkstemp(suffix='.wav')
            os.close(fd)
            
            # Объединяем данные
            audio_data = b"".join(self.audio_buffer)
            
            # Сохраняем как WAV
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(self.SAMPLE_RATE)
                wf.writeframes(audio_data)
            
            print(f"💾 Аудио сохранено: {len(audio_data)} байт")
            return path
            
        except Exception as e:
            print(f"❌ Ошибка сохранения: {e}")
            return None
    
    def speak(self, text):
        """Озвучивает текст"""
        if not text:
            return
        
        if self.tts:
            try:
                audio = self.tts.apply_tts(
                    text=text,
                    speaker='kseniya',
                    sample_rate=24000,
                    put_accent=True,
                    put_yo=True
                )
                sd.play(audio, 24000)
                sd.wait()
            except Exception as e:
                print(f"❌ Ошибка TTS: {e}")
                print(f"🔊 (Только текст): {text}")
        else:
            print(f"🔊 (Текст без озвучки): {text}")
    
    def cleanup_audio(self):
        """Очистка аудиоресурсов"""
        print("\n🧹 Очистка ресурсов...")
        
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except:
                pass
        
        if self.p:
            try:
                self.p.terminate()
            except:
                pass
        
        print("✅ Ресурсы освобождены")
    
    def run(self):
        """Запуск ассистента"""
        print("\n▶️ Запуск ассистента...")
        
        try:
            # Запускаем поток прослушивания
            listen_thread = threading.Thread(target=self.listen_loop, daemon=True)
            listen_thread.start()
            
            # Главный цикл
            while self.running:
                time.sleep(0.5)
                
        except KeyboardInterrupt:
            print("\n\n👋 Завершение по Ctrl+C...")
        finally:
            self.running = False
            self.cleanup_audio()

# Запуск
if __name__ == "__main__":
    print("="*60)
    print("🚀 ЗАПУСК АССИСТЕНТА ДЖОННИ")
    print("="*60)
    
    # Проверка моделей
    print("\n🔍 Проверка моделей...")
    
    # 1. Проверяем Vosk
    vosk_paths = ["vosk-model-small-ru", "vosk-model-small-ru-0.22"]
    vosk_found = None
    for path in vosk_paths:
        if os.path.exists(path):
            vosk_found = path
            break
    
    if not vosk_found:
        print("❌ Vosk модель не найдена!")
        print("📥 Скачайте: python download_vosk.py")
        sys.exit(1)
    else:
        print(f"✅ Vosk: {vosk_found}")
    
    # 2. Проверяем LLM
    llm_files = [
        "mistral-7b-instruct.Q4_K_M.gguf",
        "mistral.gguf", 
        "mistral-7b-v0.1.Q4_K_M.gguf"
    ]
    
    llm_found = None
    for f in llm_files:
        if os.path.exists(f):
            llm_found = f
            break
    
    if not llm_found:
        print("❌ LLM модель не найдена!")
        print("💡 Убедитесь что файл .gguf в папке")
        sys.exit(1)
    else:
        print(f"✅ LLM: {llm_found}")
    
    # Запускаем
    assistant = SimpleVoiceAssistant()
    assistant.run()