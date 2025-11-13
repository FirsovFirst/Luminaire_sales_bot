from bot_core import get_bot_response

def test_dialogues():
    """Тестирование работы с dialogues.txt"""
    test_phrases = [
        "привет",
        "как тебя зовут", 
        "что ты умеешь",
        "пока",
        "расскажи о светильниках",
        "какие цены",
        "как заказать",
        "есть доставка",
        "какой срок доставки",
        "есть гарантия",
        "непонятная фраза которой нет в диалогах"
    ]
    
    for phrase in test_phrases:
        print(f"\n👤 ТЕСТ: '{phrase}'")
        response = get_bot_response(phrase)
        print(f"🤖 ОТВЕТ: {response}")
        print("-" * 30)

if __name__ == "__main__":
    test_dialogues()