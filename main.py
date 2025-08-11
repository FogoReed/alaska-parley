import os
import logging
import subprocess
import signal
import atexit
import time
from telethon import TelegramClient, events
from telethon.tl.types import User
import aiohttp
import json
from collections import defaultdict, deque
import yaml
from dotenv import load_dotenv
import asyncio

# 🔹 Logging setup (только INFO и выше)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/bot.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 🔹 Load environment variables
load_dotenv()

# 🔹 Load configuration from YAML
with open('config.yaml', 'r') as file:
    config = yaml.safe_load(file)

# 🔹 Load persona from JSON
with open('persona.json', 'r', encoding='utf-8') as f:
    persona = json.load(f)

# Bot settings
API_ID = int(os.getenv('API_ID'))
API_HASH = os.getenv('API_HASH')
SESSION_NAME = os.getenv('SESSION_NAME')
ALLOWED_CHATS = config['allowed_chats']
ALLOWED_USERS = config['allowed_users']
HISTORY_SIZE = config['history_size']
OLLAMA_MODEL = config['ollama_model']
OLLAMA_URL = config['ollama_url']
TEMPERATURE = config['temperature']

# Initialize Telegram client
client = TelegramClient(SESSION_NAME, API_ID, API_HASH)
chat_histories = defaultdict(lambda: deque(maxlen=HISTORY_SIZE))

# Ollama process management
ollama_process = None

def start_ollama():
    global ollama_process
    try:
        logger.info("Запуск Ollama...")
        ollama_process = subprocess.Popen(
            ["ollama", "run", OLLAMA_MODEL],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        time.sleep(3)
    except Exception as e:
        logger.error(f"Не удалось запустить Ollama: {str(e)}")
        raise

def stop_ollama():
    global ollama_process
    if ollama_process:
        ollama_process.terminate()
        try:
            ollama_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            ollama_process.kill()
            ollama_process.wait()
        ollama_process = None

atexit.register(stop_ollama)

def handle_shutdown(signum, frame):
    stop_ollama()
    raise SystemExit

signal.signal(signal.SIGINT, handle_shutdown)
signal.signal(signal.SIGTERM, handle_shutdown)

# 🔹 Системный промт собирается из persona.json
system_prompt = (
    f"Ти — {persona['имя']}, {persona['роль']}. "
    f"{persona['фон']}. "
    f"Стиль: {persona['стиль']}. "
    f"Характер: {persona['характер']}. "
    "Правила:\n- " + "\n- ".join(persona['правила'])
)

async def summarize_history(chat_id):
    if len(chat_histories[chat_id]) >= 10 and len(chat_histories[chat_id]) % 10 == 0:
        last_msgs = list(chat_histories[chat_id])[-10:]
        summary_prompt = f"Стисло підсумуй зміст цих повідомлень:\n" + "\n".join(last_msgs)
        payload = {"model": OLLAMA_MODEL, "prompt": summary_prompt}
        async with aiohttp.ClientSession() as session:
            async with session.post(OLLAMA_URL, json=payload) as resp:
                data = await resp.json()
                summary = data.get("response", "").strip()
                if summary:
                    chat_histories[chat_id].appendleft(f"[Summary]: {summary}")

def split_by_newlines(text, max_len=4000):
    blocks = text.split("\n\n")
    messages, current = [], ""
    for block in blocks:
        if len(current) + len(block) < max_len:
            current += block + "\n\n"
        else:
            messages.append(current.strip())
            current = block + "\n\n"
    if current:
        messages.append(current.strip())
    return messages

async def ask_ollama(history_messages, event, chat_id):
    prompt = f"{system_prompt}\n\n" + "\n".join(history_messages) + "\nТи:"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "options": {
            "temperature": TEMPERATURE
        }
    }
    logger.info("Отправка промта в Ollama...")

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(OLLAMA_URL, json=payload) as response:
                response.raise_for_status()
                buffer = ""
                async for line in response.content:
                    if not line:
                        continue
                    try:
                        data = json.loads(line.decode("utf-8"))
                    except json.JSONDecodeError:
                        continue
                    if "response" in data:
                        chunk = data["response"]
                        buffer += chunk
                        if any(p in buffer for p in [".", "!", "?"]) or len(buffer) > 200:
                            for msg in split_by_newlines(buffer):
                                await event.respond(msg.strip())
                                chat_histories[chat_id].append(f"[Bot]: {msg.strip()}")
                            buffer = ""
                if buffer:
                    for msg in split_by_newlines(buffer):
                        await event.respond(msg.strip())
                        chat_histories[chat_id].append(f"[Bot]: {msg.strip()}")

    except Exception as e:
        logger.error(f"Ollama API error: {e}")
        await event.respond("Сталася помилка при обробці запиту.")

    await summarize_history(chat_id)

@client.on(events.NewMessage(incoming=True))
async def handler(event):
    try:
        if not (event.is_private and event.sender_id in ALLOWED_USERS) and event.chat_id not in ALLOWED_CHATS:
            return
        if event.out:
            return

        sender = await event.get_sender()
        sender_name = sender.first_name if isinstance(sender, User) else "User"
        user_text = f"[{sender_name}]: {event.raw_text}"
        chat_id = str(event.chat_id)
        chat_histories[chat_id].append(user_text)

        if event.raw_text == "/reset":
            chat_histories[chat_id].clear()
            await event.respond("Історію очищено!")
            return

        if event.raw_text == "/stop":
            await event.respond("Зупиняю...")
            stop_ollama()
            await client.disconnect()
            return

        await ask_ollama(chat_histories[chat_id], event, chat_id)

    except Exception as e:
        logger.error(f"Handler error: {e}")
        await event.respond("Сталася помилка в обробці повідомлення.")

async def main():
    try:
        start_ollama()
        await client.start()
        print("🚀 Userbot запущен!")
        await client.run_until_disconnected()
    finally:
        stop_ollama()

if __name__ == "__main__":
    asyncio.run(main())
