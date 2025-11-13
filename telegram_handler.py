from telegram import Update, ReplyKeyboardMarkup, KeyboardButton
from telegram.ext import Updater, CommandHandler, MessageHandler, Filters, CallbackContext
import os
from dotenv import load_dotenv
from bot_core import get_bot_response, get_bot_stats, get_recent_interactions, force_retrain
from ml_model import MLIntentClassifier

load_dotenv()

class TelegramBotHandler:
    def __init__(self, token):
        self.token = token
        self.updater = None
    
    def get_main_menu_keyboard(self):
        """Упрощенная клавиатура главного меню"""
        keyboard = [
            [KeyboardButton("🔮 Каталог"), KeyboardButton("💰 Цены")],
            [KeyboardButton("🛍 Заказать"), KeyboardButton("📞 Контакты")],
            [KeyboardButton("💡 Помощь")]
        ]
        return ReplyKeyboardMarkup(keyboard, resize_keyboard=True, one_time_keyboard=False)
    
    def get_categories_keyboard(self):
        """Упрощенная клавиатура категорий"""
        keyboard = [
            [KeyboardButton("🔮 Подвесные"), KeyboardButton("🪔 Настенные")],
            [KeyboardButton("💡 Настольные"), KeyboardButton("🏠 Главное меню")]
        ]
        return ReplyKeyboardMarkup(keyboard, resize_keyboard=True, one_time_keyboard=False)
    
    def get_product_keyboard(self):
        """Клавиатура для работы с товарами"""
        keyboard = [
            [KeyboardButton("📏 Характеристики")],
            [KeyboardButton("🛍 Заказать")],
            [KeyboardButton("🏠 Главное меню")]
        ]
        return ReplyKeyboardMarkup(keyboard, resize_keyboard=True, one_time_keyboard=False)
    
    def start_command(self, update: Update, context: CallbackContext) -> None:
        """Обработчик команды /start"""
        welcome_text = """
🌟 Добро пожаловать в магазин светильников "Светлый угол"! 🌟

Я ваш персональный консультант по светильникам. Выберите действие из меню ниже 👇
        """
        update.message.reply_text(
            welcome_text, 
            reply_markup=self.get_main_menu_keyboard()
        )
    
    def help_command(self, update: Update, context: CallbackContext) -> None:
        """Обработчик команды /help"""
        help_text = """
Доступные команды:
/start - начать диалог
/help - показать справку  
/catalog - посмотреть каталог
/stats - статистика бота
/retrain - переобучить модель (админ)

Используйте кнопки для быстрой навигации! 🎯
        """
        update.message.reply_text(
            help_text, 
            reply_markup=self.get_main_menu_keyboard()
        )
    
    def catalog_command(self, update: Update, context: CallbackContext) -> None:
        """Обработчик команды /catalog"""
        catalog_text = "🏮 *КАТАЛОГ СВЕТИЛЬНИКОВ* 🏮\n\nВыберите категорию:"
        update.message.reply_text(
            catalog_text,
            reply_markup=self.get_categories_keyboard()
        )
    
    def stats_command(self, update: Update, context: CallbackContext) -> None:
        """Обработчик команды /stats"""
        stats = get_bot_stats()
        total = sum([stats.get('ml_intent', 0), stats.get('dialogues', 0), 
                    stats.get('rule_based', 0), stats.get('failure', 0)])
        
        if total == 0:
            stats_text = "📊 Статистика пока недоступна"
        else:
            stats_text = f"""
📊 *Статистика работы бота:*

• ML модель: {stats.get('ml_intent', 0)} ({stats.get('ml_intent', 0)/total*100:.1f}%)
• Диалоги: {stats.get('dialogues', 0)} ({stats.get('dialogues', 0)/total*100:.1f}%)
• Rule-based: {stats.get('rule_based', 0)} ({stats.get('rule_based', 0)/total*100:.1f}%)
• Заглушки: {stats.get('failure', 0)} ({stats.get('failure', 0)/total*100:.1f}%)

*Всего обработано:* {total} сообщений
*Взаимодействий в логе:* {stats.get('interactions_total', 0)}
            """
        update.message.reply_text(stats_text)
    
    def retrain_command(self, update: Update, context: CallbackContext) -> None:
        """Обработчик команды /retrain для переобучения модели"""
        update.message.reply_text("🔄 Запуск принудительного переобучения модели...")
        
        if force_retrain():
            update.message.reply_text("✅ Модель успешно переобучена на новых данных!")
        else:
            update.message.reply_text("❌ Не удалось переобучить модель")
    
    def handle_message(self, update: Update, context: CallbackContext) -> None:
        """Обработчик текстовых сообщений"""
        user_message = update.message.text
        bot_response = get_bot_response(user_message)
        
        # Определяем клавиатуру по контексту
        reply_markup = self._get_context_keyboard(user_message)
        
        update.message.reply_text(bot_response, reply_markup=reply_markup, parse_mode='Markdown')
        
        # Логирование в консоль
        print(f"👤: {user_message}")
        print(f"🤖: {bot_response}")
        print("-" * 40)
    
    def _get_context_keyboard(self, user_message: str) -> ReplyKeyboardMarkup:
        """Определяет подходящую клавиатуру по контексту"""
        user_message_lower = user_message.lower()
        
        if any(word in user_message_lower for word in ['каталог', 'ассортимент']):
            return self.get_categories_keyboard()
        
        if any(word in user_message_lower for word in ['подвесные', 'настенные', 'настольные', 'бра', 'люстра']):
            return self.get_product_keyboard()
        
        if any(word in user_message_lower for word in ['характеристики', 'цена', 'детали', 'стоимость']):
            return self.get_product_keyboard()
        
        if any(word in user_message_lower for word in ['заказ', 'купить', 'оформить']):
            return self.get_product_keyboard()
        
        return self.get_main_menu_keyboard()
    
    def setup_handlers(self):
        """Настройка обработчиков"""
        dispatcher = self.updater.dispatcher
        
        dispatcher.add_handler(CommandHandler("start", self.start_command))
        dispatcher.add_handler(CommandHandler("help", self.help_command))
        dispatcher.add_handler(CommandHandler("catalog", self.catalog_command))
        dispatcher.add_handler(CommandHandler("stats", self.stats_command))
        dispatcher.add_handler(CommandHandler("retrain", self.retrain_command))
        dispatcher.add_handler(MessageHandler(Filters.text & ~Filters.command, self.handle_message))
    
    def start_bot(self):
        """Запуск бота"""
        self.updater = Updater(self.token)
        self.setup_handlers()
        
        print("🤖 Бот для продажи светильников запущен!")
        print("📚 Использует ML модель с авто-обучением")
        print("🔄 Авто-обучение при 20+ взаимодействиях")
        print("⏹ Ctrl+C для остановки")
        
        self.updater.start_polling()
        self.updater.idle()

def start_telegram_bot():
    """Запуск Telegram бота"""
    token = os.getenv('TELEGRAM_BOT_TOKEN')
    
    if not token:
        print("❌ Ошибка: TELEGRAM_BOT_TOKEN не найден")
        print("💡 Создайте файл .env с TELEGRAM_BOT_TOKEN=ваш_токен")
        return
    
    bot_handler = TelegramBotHandler(token)
    bot_handler.start_bot()
