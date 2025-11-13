from dotenv import load_dotenv
from telegram_handler import start_telegram_bot

def main():
    load_dotenv()
    print("🤖 Бот для продажи светильников запущен!")
    start_telegram_bot()

if __name__ == "__main__":
    main()
