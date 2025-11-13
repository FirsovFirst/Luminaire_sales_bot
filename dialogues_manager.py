import os
import json
import random
import nltk
from datetime import datetime
from ml_model import MLIntentClassifier
from config import BOT_CONFIG

class DialoguesManager:
    """Менеджер для работы с диалогами и авто-обучением"""
    
    def __init__(self, ml_classifier: MLIntentClassifier):
        self.dialogues_path = 'data/dialogues.txt'
        self.interactions_log_path = 'data/user_interactions.json'
        self.training_data_path = 'data/training_data.json'
        self.ml_classifier = ml_classifier
        self.max_log_size = 50  # Уменьшен размер лога
        self.retrain_threshold = 20  # Порог для переобучения
        self.dialogues_data = []
        self.load_dialogues()
        self.setup_auto_training()
    
    def setup_auto_training(self):
        """Настройка авто-обучения при старте"""
        # Проверяем, нужно ли переобучить модель на существующих данных
        if os.path.exists(self.interactions_log_path):
            try:
                with open(self.interactions_log_path, 'r', encoding='utf-8') as f:
                    interactions = json.load(f)
                
                if len(interactions) >= self.retrain_threshold:
                    print("🔄 Обнаружены данные для авто-обучения...")
                    self.process_interactions_for_training()
            except Exception as e:
                print(f"❌ Ошибка при проверке авто-обучения: {e}")
    
    def load_dialogues(self):
        """Загрузка диалогов с ограничением"""
        try:
            if not os.path.exists(self.dialogues_path):
                print(f"⚠️ Файл {self.dialogues_path} не найден")
                self.dialogues_data = []
                return
            
            with open(self.dialogues_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            dialogues = []
            lines = content.split('\n')
            current_question = None
            count = 0
            max_dialogues = 1000
            
            for line in lines:
                if count >= max_dialogues:
                    break
                    
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                    
                if line.startswith('-'):
                    replica = line[1:].strip()
                    if current_question is None:
                        current_question = replica
                    else:
                        dialogues.append((current_question, replica))
                        current_question = None
                        count += 1
                else:
                    current_question = None
            
            self.dialogues_data = dialogues
            print(f"✅ Загружено {len(dialogues)} диалогов из dialogues.txt (ограничение: {max_dialogues})")
            
        except Exception as e:
            print(f"❌ Ошибка загрузки диалогов: {e}")
            self.dialogues_data = []
    
    def find_best_response(self, user_message, similarity_threshold=0.3):
        """Поиск лучшего ответа по схожести с вопросами"""
        if not self.dialogues_data:
            return None
        
        user_message_clean = self.clean_phrase(user_message)
        best_match = None
        best_similarity = 0
        
        for question, answer in self.dialogues_data:
            question_clean = self.clean_phrase(question)
            
            if not question_clean:
                continue
            
            # Вычисляем схожесть
            distance = nltk.edit_distance(user_message_clean, question_clean)
            max_len = max(len(user_message_clean), len(question_clean))
            similarity = 1 - (distance / max_len) if max_len > 0 else 0
            
            # Дополнительная проверка по словам
            words_match = self.words_similarity(user_message_clean, question_clean)
            total_similarity = (similarity + words_match) / 2
            
            if total_similarity > best_similarity and total_similarity >= similarity_threshold:
                best_similarity = total_similarity
                best_match = answer
        
        return best_match
    
    def words_similarity(self, text1, text2):
        """Дополнительная проверка по совпадению слов"""
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return 0
        
        common_words = words1.intersection(words2)
        return len(common_words) / max(len(words1), len(words2))
    
    def clean_phrase(self, phrase):
        """Очистка фразы"""
        phrase = phrase.lower().strip()
        alphabet = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя- '
        result = ''.join(symbol for symbol in phrase if symbol in alphabet)
        return ' '.join(result.split())
    
    def log_interaction(self, user_message, bot_response, source):
        """Логирование взаимодействия с авто-обучением"""
        try:
            os.makedirs('data', exist_ok=True)
            
            logs = []
            if os.path.exists(self.interactions_log_path):
                try:
                    with open(self.interactions_log_path, 'r', encoding='utf-8') as f:
                        logs = json.load(f)
                except:
                    logs = []
            
            interaction = {
                'timestamp': datetime.now().isoformat(),
                'user_message': user_message,
                'bot_response': bot_response,
                'source': source
            }
            
            logs.append(interaction)
            
            # Ограничиваем размер лога и проверяем порог для обучения
            if len(logs) > self.max_log_size:
                logs = logs[-self.max_log_size:]
            
            # Сохраняем обновленный лог
            with open(self.interactions_log_path, 'w', encoding='utf-8') as f:
                json.dump(logs, f, ensure_ascii=False, indent=2)
            
            # Проверяем, нужно ли запустить обучение
            if len(logs) >= self.retrain_threshold:
                self.process_interactions_for_training()
                
        except Exception as e:
            print(f"❌ Ошибка логирования: {e}")
    
    def process_interactions_for_training(self):
        """Обработка взаимодействий для обучения модели с улучшенной логикой"""
        try:
            if not os.path.exists(self.interactions_log_path):
                return
            
            with open(self.interactions_log_path, 'r', encoding='utf-8') as f:
                interactions = json.load(f)
            
            if not interactions:
                return
            
            print(f"🔍 Анализ {len(interactions)} взаимодействий для обучения...")
            
            training_examples = []
            failure_examples = []
            
            for interaction in interactions:
                user_message = interaction['user_message']
                source = interaction['source']
                
                # Особенно обрабатываем failure-сообщения
                if source == 'failure':
                    intent = self.guess_intent_from_message(user_message)
                    if intent:
                        failure_examples.append({
                            'text': user_message,
                            'intent': intent,
                            'original_source': source
                        })
                else:
                    # Для остальных источников используем обычную логику
                    intent = self.map_source_to_intent(source, user_message)
                    if intent:
                        training_examples.append({
                            'text': user_message,
                            'intent': intent,
                            'original_source': source
                        })
            
            # Сначала добавляем failure-примеры (они самые ценные)
            added_count = 0
            for example in failure_examples:
                if self.ml_classifier.add_training_example(example['text'], example['intent']):
                    added_count += 1
                    print(f"🎯 Добавлен failure-пример: '{example['text']}' -> {example['intent']}")
            
            # Затем обычные примеры
            for example in training_examples:
                if self.ml_classifier.add_training_example(example['text'], example['intent']):
                    added_count += 1
            
            if added_count > 0:
                print(f"✅ Добавлено {added_count} новых примеров для обучения")
                
                # Переобучаем модель
                if self.ml_classifier.retrain_if_needed():
                    print("🎯 Модель успешно переобучена на новых данных!")
                    
                    # Очищаем лог после успешного обучения
                    self.clear_interactions_log()
                else:
                    print("⚠️ Не удалось переобучить модель")
            else:
                print("ℹ️ Не найдено новых примеров для обучения. Очищаем лог.")
                self.clear_interactions_log()
                
        except Exception as e:
            print(f"❌ Ошибка обработки взаимодействий: {e}")
    
    def map_source_to_intent(self, source, user_message):
        """Улучшенное определение интента на основе источника и сообщения"""
        # Если источник уже содержит интент
        if source.startswith('ml_'):
            return source[3:]
        elif source.startswith('rule_'):
            return source[5:]
        elif source == 'hybrid':
            # Для hybrid используем улучшенное определение
            return self.guess_intent_from_message(user_message)
        elif source == 'failure':
            # Для failure тоже пытаемся определить интент
            intent = self.guess_intent_from_message(user_message)
            if intent:
                print(f"🔍 Авто-определение интента для failure: '{user_message}' -> {intent}")
            return intent
        
        return None

    def guess_intent_from_message(self, user_message):
        """Улучшенное определение интента по содержанию сообщения"""
        message_lower = user_message.lower()
        message_clean = self.clean_phrase(user_message)
        
        # Расширенная эвристика для определения интентов
        intent_mappings = {
            'hello': ['привет', 'здравствуйте', 'добрый', 'хай', 'hello', 'доброе', 'приветик'],
            'catalog_request': ['каталог', 'ассортимент', 'что есть', 'светильник', 'показать товар', 'выбор'],
            'pendant_lamps': ['подвесные', 'люстра', 'потолочный', 'подвесной', 'потолок'],
            'wall_lamps': ['настенные', 'бра', 'стеновой', 'на стену', 'настенный', 'стеновые'],
            'table_lamps': ['настольные', 'лампа', 'ночник', 'на стол', 'настольный', 'рабочий'],
            'price_request': ['цена', 'стоимость', 'сколько стоит', 'цен', 'прайс', 'деньги'],
            'buy_request': ['купить', 'заказать', 'оформить', 'покупка', 'приобрести', 'доставка', 'заказ'],
            'contacts_request': ['контакты', 'адрес', 'телефон', 'связаться', 'звонок', 'позвонить'],
            'help_request': ['помощь', 'помоги', 'выбрать', 'совет', 'рекомендац', 'не знаю'],
            'specs_request': ['характеристики', 'описание', 'параметр', 'детал', 'технический', 'свойств'],
            'thanks': ['спасибо', 'благодарю', 'thanks', 'мерси', 'спс']
        }
        
        # Проверяем точные совпадения с примерами из конфига
        for intent, intent_data in BOT_CONFIG['intents'].items():
            for example in intent_data['examples']:
                example_clean = self.clean_phrase(example)
                if example_clean and example_clean in message_clean:
                    return intent
        
        # Проверяем по ключевым словам
        for intent, keywords in intent_mappings.items():
            if any(keyword in message_lower for keyword in keywords):
                return intent
        
        return None
    
    def clear_interactions_log(self):
        """Очистка лога взаимодействий"""
        try:
            with open(self.interactions_log_path, 'w', encoding='utf-8') as f:
                json.dump([], f)
            print("🧹 Лог взаимодействий очищен после обучения")
        except Exception as e:
            print(f"❌ Ошибка очистки лога: {e}")
    
    def get_recent_interactions(self, count=10):
        """Получение последних взаимодействий"""
        try:
            if not os.path.exists(self.interactions_log_path):
                return []
            
            with open(self.interactions_log_path, 'r', encoding='utf-8') as f:
                logs = json.load(f)
            
            return logs[-count:]
        except Exception as e:
            print(f"❌ Ошибка загрузки логов: {e}")
            return []
    
    def get_interactions_stats(self):
        """Статистика по взаимодействиям"""
        try:
            if not os.path.exists(self.interactions_log_path):
                return {"total": 0, "sources": {}}
            
            with open(self.interactions_log_path, 'r', encoding='utf-8') as f:
                interactions = json.load(f)
            
            stats = {"total": len(interactions), "sources": {}}
            
            for interaction in interactions:
                source = interaction['source']
                stats['sources'][source] = stats['sources'].get(source, 0) + 1
            
            return stats
        except Exception as e:
            print(f"❌ Ошибка получения статистики: {e}")
            return {"total": 0, "sources": {}}
