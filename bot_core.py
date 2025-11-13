import random
import nltk
from config import BOT_CONFIG
from dialogues_manager import DialoguesManager
from ml_model import MLIntentClassifier

def clear_phrase(phrase):
    """Очистка фразы"""
    phrase = phrase.lower().strip()
    alphabet = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя- '
    result = ''.join(symbol for symbol in phrase if symbol in alphabet)
    return ' '.join(result.split())

class LightingSalesBot:
    def __init__(self):
        self.ml_classifier = MLIntentClassifier()
        self.dialogues_manager = DialoguesManager(self.ml_classifier)
        self.stats = {
            'ml_intent': 0,
            'dialogues': 0, 
            'rule_based': 0,
            'failure': 0
        }
        
        if not self.ml_classifier.initialize():
            print("⚠️ ML модель не инициализирована, используется rule-based")

    def get_answer_by_intent(self, intent):
        """Получение ответа по намерению"""
        if intent in BOT_CONFIG['intents']:
            responses = BOT_CONFIG['intents'][intent]['responses']
            return random.choice(responses)
        return None

    def classify_intent_rule_based(self, replica):
        """Rule-based классификация намерения"""
        replica_clear = clear_phrase(replica)
        
        for intent, intent_data in BOT_CONFIG['intents'].items():
            for example in intent_data['examples']:
                example_clear = clear_phrase(example)
                if not example_clear:
                    continue
                    
                if replica_clear == example_clear:
                    return intent
                
                distance = nltk.edit_distance(replica_clear, example_clear)
                similarity = 1 - (distance / max(len(example_clear), 1))
                
                if similarity >= 0.6:
                    return intent
        
        return None

    def get_failure_phrase(self):
        """Получение фразы при неудаче"""
        return random.choice(BOT_CONFIG['failure_phrases'])

    def find_best_response(self, replica):
        """Объединенный поиск ответа"""
        print("🔍 Поиск ответа в rule-based...")
        intent = self.classify_intent_rule_based(replica)
        if intent:
            response = self.get_answer_by_intent(intent)
            if response:
                self.stats['rule_based'] += 1
                print(f"✅ Найден ответ rule-based: {intent}")
                return response

        print("🔍 Поиск ответа в диалогах...")
        dialogue_response = self.dialogues_manager.find_best_response(replica)
        if dialogue_response:
            self.stats['dialogues'] += 1
            print(f"✅ Найден ответ в диалогах")
            return dialogue_response
        
        print("❌ Ответ не найден")
        return None

    def process_message(self, replica):
        """Основная функция обработки сообщения"""
        print(f"\n🎯 Обработка сообщения: '{replica}'")
        
        # 1. Пробуем ML модель
        if self.ml_classifier.is_trained:
            print("🧠 Проверяем ML модель...")
            intent, confidence = self.ml_classifier.predict_intent(replica)
            
            if intent and confidence >= 0.3:
                response = self.get_answer_by_intent(intent)
                if response:
                    self.stats['ml_intent'] += 1
                    self.dialogues_manager.log_interaction(replica, response, f"ml_{intent}")
                    print(f"🎉 ОТВЕТ ОТ ML: {intent}")
                    return response
            else:
                print("🤖 ML не дал уверенного ответа, продолжаем поиск...")
        else:
            print("🤖 ML модель не обучена, пропускаем...")
        
        # 2. Пробуем другие методы
        response = self.find_best_response(replica)
        if response:
            source = "hybrid"
            self.dialogues_manager.log_interaction(replica, response, source)
            print(f"🎉 ОТВЕТ ОТ ГИБРИДНОЙ СИСТЕМЫ")
            return response
        
        # 3. Фраза-заглушка
        self.stats['failure'] += 1
        response = self.get_failure_phrase()
        self.dialogues_manager.log_interaction(replica, response, "failure")
        print("🎉 ОТВЕТ: ЗАГЛУШКА")
        return response

    def get_stats(self):
        """Получение статистики"""
        interactions_stats = self.dialogues_manager.get_interactions_stats()
        return {
            **self.stats,
            "interactions_total": interactions_stats["total"],
            "interactions_sources": interactions_stats["sources"]
        }

    def get_recent_interactions(self, count=10):
        """Получение последних взаимодействий"""
        return self.dialogues_manager.get_recent_interactions(count)

    def learn_from_feedback(self, user_message, correct_intent):
        """Обучение модели на основе обратной связи"""
        success = self.ml_classifier.add_training_example(user_message, correct_intent)
        if success:
            self.ml_classifier.retrain_if_needed()
        return success

    def force_retrain(self):
        """Принудительное переобучение"""
        self.dialogues_manager.process_interactions_for_training()

# Глобальный экземпляр бота
bot_instance = LightingSalesBot()

def get_bot_response(message):
    return bot_instance.process_message(message)

def get_bot_stats():
    return bot_instance.get_stats()

def get_recent_interactions(count=10):
    return bot_instance.get_recent_interactions(count)

def learn_from_feedback(user_message, correct_intent):
    return bot_instance.learn_from_feedback(user_message, correct_intent)

def force_retrain():
    return bot_instance.force_retrain()
