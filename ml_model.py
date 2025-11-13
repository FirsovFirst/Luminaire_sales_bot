import os
import pickle
import json
import nltk
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from datetime import datetime
from config import BOT_CONFIG

class MLIntentClassifier:
    """ML модель для классификации намерений с улучшенным переобучением"""
    
    def __init__(self):
        self.vectorizer = None
        self.classifier = None
        self.is_trained = False
        self.model_path = 'data/ml_model.pkl'
        self.training_data_path = 'data/training_data.json'
        self.prediction_cache = {}
        self.cache_size = 1000
        self.last_retrain_time = None
        self.min_retrain_interval = 3600  # 1 час между переобучениями
        
        os.makedirs('data', exist_ok=True)
    
    def prepare_training_data(self):
        """Подготовка данных для обучения из BOT_CONFIG и сохраненных данных"""
        X_text = []
        y = []
        
        # Данные из конфига
        for intent, intent_data in BOT_CONFIG['intents'].items():
            for example in intent_data['examples']:
                X_text.append(self.clean_phrase(example))
                y.append(intent)
        
        # Загружаем дополнительные данные
        if os.path.exists(self.training_data_path):
            try:
                with open(self.training_data_path, 'r', encoding='utf-8') as f:
                    saved_data = json.load(f)
                
                saved_X = saved_data.get('X', [])
                saved_y = saved_data.get('y', [])
                
                # Добавляем только уникальные примеры
                for text, intent in zip(saved_X, saved_y):
                    if text not in X_text:  # Избегаем дубликатов
                        X_text.append(text)
                        y.append(intent)
                
                print(f"📚 Загружено {len(saved_X)} дополнительных примеров")
            except Exception as e:
                print(f"❌ Ошибка загрузки данных: {e}")
        
        return X_text, y
    
    def clean_phrase(self, phrase):
        """Очистка фразы"""
        phrase = phrase.lower().strip()
        alphabet = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя- '
        result = ''.join(symbol for symbol in phrase if symbol in alphabet)
        return ' '.join(result.split())
    
    def train_model(self):
        """Обучение модели с улучшенной обработкой"""
        X_text, y = self.prepare_training_data()
        
        if len(X_text) < 2:
            print("❌ Недостаточно данных для обучения")
            return False
        
        print(f"🎯 Обучение модели на {len(X_text)} примерах...")
        
        try:
            # Разделяем данные
            X_train, X_test, y_train, y_test = train_test_split(
                X_text, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Создаем и обучаем модель
            self.vectorizer = TfidfVectorizer(
                analyzer='char', 
                ngram_range=(2, 4),
                min_df=2,  # Игнорируем редкие термины
                max_features=10000
            )
            X_train_vec = self.vectorizer.fit_transform(X_train)
            
            self.classifier = LinearSVC(
                random_state=42,
                class_weight='balanced'  # Балансировка классов
            )
            self.classifier.fit(X_train_vec, y_train)
            
            # Оцениваем качество
            X_test_vec = self.vectorizer.transform(X_test)
            accuracy = self.classifier.score(X_test_vec, y_test)
            
            print(f"✅ Модель обучена. Точность: {accuracy:.2f}")
            print(f"📊 Размер словаря: {len(self.vectorizer.vocabulary_)}")
            print(f"🎯 Количество классов: {len(set(y))}")
            
            self.is_trained = True
            self.last_retrain_time = datetime.now()
            self.prediction_cache.clear()
            return True
            
        except Exception as e:
            print(f"❌ Ошибка обучения модели: {e}")
            return False
    
    def save_model(self):
        """Сохранение модели на диск"""
        if not self.is_trained:
            return False
        
        try:
            model_data = {
                'vectorizer': self.vectorizer,
                'classifier': self.classifier,
                'timestamp': datetime.now().isoformat(),
                'last_retrain': self.last_retrain_time.isoformat() if self.last_retrain_time else None
            }
            
            with open(self.model_path, 'wb') as f:
                pickle.dump(model_data, f)
            
            print(f"💾 Модель сохранена: {self.model_path}")
            return True
        except Exception as e:
            print(f"❌ Ошибка сохранения модели: {e}")
            return False
    
    def load_model(self):
        """Загрузка модели с диска"""
        try:
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.vectorizer = model_data['vectorizer']
            self.classifier = model_data['classifier']
            self.is_trained = True
            
            if 'last_retrain' in model_data and model_data['last_retrain']:
                self.last_retrain_time = datetime.fromisoformat(model_data['last_retrain'])
            
            print(f"📂 Модель загружена (обучена: {model_data['timestamp']})")
            return True
        except FileNotFoundError:
            print("❌ Сохраненная модель не найдена")
            return False
        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            return False
    
    def initialize(self):
        """Инициализация модели (загрузка или обучение)"""
        if self.load_model():
            return True
        
        print("🔄 Обучение новой модели...")
        if self.train_model():
            self.save_model()
            return True
        
        return False
    
    def predict_intent(self, replica, confidence_threshold=0.3):
        """Предсказание намерения с улучшенным логированием"""
        if not self.is_trained:
            print("❌ ML модель не обучена")
            return None, 0.0
        
        replica_clean = self.clean_phrase(replica)
        if not replica_clean:
            print("❌ Пустое сообщение после очистки")
            return None, 0.0
        
        try:
            # Преобразуем фразу в вектор
            X_vec = self.vectorizer.transform([replica_clean])
            
            # Получаем предсказание
            intent = self.classifier.predict(X_vec)[0]
            
            # Получаем уверенность предсказания
            decision_scores = self.classifier.decision_function(X_vec)[0]
            confidence = self._softmax(decision_scores)[np.argmax(decision_scores)]
            
            # Логируем топ-3 предсказания для диагностики
            top_indices = np.argsort(decision_scores)[-3:][::-1]
            top_intents = [self.classifier.classes_[i] for i in top_indices]
            top_confidences = [self._softmax(decision_scores)[i] for i in top_indices]
            
            print(f"🔍 ML топ-3 предсказания для '{replica}':")
            for i, (intent_name, conf) in enumerate(zip(top_intents, top_confidences)):
                print(f"   {i+1}. {intent_name}: {conf:.3f}")
            
            # Упрощенная проверка - только по уверенности
            if confidence >= confidence_threshold:
                result = (intent, confidence)
                print(f"✅ ML принято: '{replica}' -> {intent} (уверенность: {confidence:.3f})")
            else:
                result = (None, confidence)
                print(f"⚠️ ML отклонено: уверенность {confidence:.3f} < порога {confidence_threshold}")
            
            return result
            
        except Exception as e:
            print(f"❌ Ошибка предсказания ML: {e}")
            return None, 0.0
    
    def _softmax(self, x):
        """Вычисление softmax для получения вероятностей"""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()
    
    def add_training_example(self, text, intent):
        """Добавление нового примера для обучения"""
        try:
            # Проверяем, что интент существует
            if intent not in BOT_CONFIG['intents']:
                print(f"⚠️ Интент '{intent}' не найден в конфигурации")
                return False
            
            # Загружаем текущие данные
            if os.path.exists(self.training_data_path):
                with open(self.training_data_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            else:
                data = {'X': [], 'y': []}
            
            # Добавляем новый пример
            clean_text = self.clean_phrase(text)
            if clean_text and clean_text not in data['X']:
                data['X'].append(clean_text)
                data['y'].append(intent)
                
                # Сохраняем обновленные данные
                with open(self.training_data_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                
                print(f"✅ Добавлен новый пример: '{text}' -> {intent}")
                return True
            else:
                print(f"ℹ️ Пример уже существует: '{text}'")
                return False
                
        except Exception as e:
            print(f"❌ Ошибка добавления примера: {e}")
            return False
    
    def retrain_if_needed(self, new_examples_min=5):
        """Переобучение модели при накоплении новых примеров"""
        # Проверяем временной интервал
        if (self.last_retrain_time and 
            (datetime.now() - self.last_retrain_time).seconds < self.min_retrain_interval):
            print("⏰ Слишком рано для переобучения (интервал 1 час)")
            return False
        
        if not os.path.exists(self.training_data_path):
            return False
        
        try:
            with open(self.training_data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Если накопилось достаточно новых примеров
            if len(data['X']) >= new_examples_min:
                print("🔄 Автоматическое переобучение модели...")
                if self.train_model():
                    self.save_model()
                    print("✅ Модель успешно переобучена")
                    return True
            else:
                print(f"ℹ️ Для переобучения нужно {new_examples_min} примеров, сейчас {len(data['X'])}")
        except Exception as e:
            print(f"❌ Ошибка переобучения: {e}")
        
        return False
    
    def get_training_stats(self):
        """Статистика по обучающим данным"""
        try:
            if os.path.exists(self.training_data_path):
                with open(self.training_data_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                return {
                    'total_examples': len(data.get('X', [])),
                    'intents_distribution': dict(zip(*np.unique(data.get('y', []), return_counts=True)))
                }
            return {'total_examples': 0, 'intents_distribution': {}}
        except Exception as e:
            print(f"❌ Ошибка получения статистики обучения: {e}")
            return {'total_examples': 0, 'intents_distribution': {}}
