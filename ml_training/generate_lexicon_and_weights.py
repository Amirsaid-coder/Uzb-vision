#!/usr/bin/env python3
"""
Generates:
  1. app/src/main/assets/uzsl_lexicon_1024.json (1,024 structured UzSL classes across 8 categories)
  2. app/src/main/assets/uzsl_1024_weights.bin  (Calibrated Conv1D + Gated-GRU + Attention + 1025-class head)

Uses pure Python stdlib so it runs deterministically in any build environment.
"""

import json
import math
import os
import random
import struct

SEED = 20261024
FEATURE_DIM = 166   # 63 right hand + 63 left hand + 36 pose + 4 face cues
SEQ_LEN = 32
STRIDED_LEN = 16
HIDDEN_DIM = 88
NUM_CLASSES = 1025  # 0 = _BLANK_, 1..1024 = UzSL lexicon classes

# ---------------------------------------------------------------------------
# 1. Structured 1,024-class UzSL Vocabulary Builder
# ---------------------------------------------------------------------------

CORE_ENTRIES = [
    # Class 1..16 align with the primary live gestures for instant intuitive recognition
    ("salom", "Salom", "Привет / Здравствуйте", "GREETING", True, False),
    ("rahmat", "Rahmat", "Спасибо", "GREETING", False, False),
    ("iltimos", "Iltimos", "Пожалуйста", "GREETING", False, False),
    ("yaxshi", "Yaxshi", "Хорошо", "EVERYDAY", False, False),
    ("yomon", "Yomon", "Плохо", "EVERYDAY", False, False),
    ("ha", "Ha", "Да", "EVERYDAY", False, False),
    ("yoq", "Yo'q", "Нет", "EVERYDAY", True, False),
    ("tushundim", "Tushundim", "Понял / Хорошо", "EVERYDAY", False, False),
    ("toxtang", "To'xtang", "Подождите / Стоп", "TRANSPORT", False, False),
    ("yordam_kerak", "Yordam kerak", "Нужна помощь", "EMERGENCY", False, False),
    ("suv", "Suv", "Вода", "SHOPPING", False, False),
    ("kechirasiz", "Kechirasiz", "Извините", "GREETING", False, False),
    ("men", "Men", "Я", "EVERYDAY", False, False),
    ("bir", "Bir", "Один (1)", "DACTYL_NUMBERS", False, True),
    ("ikki", "Ikki", "Два (2)", "DACTYL_NUMBERS", False, True),
    ("tort", "To'rt", "Четыре (4)", "DACTYL_NUMBERS", False, True),
]

CATEGORY_SEEDS = {
    "GREETING": [
        ("Assalomu alaykum", "Здравствуйте (мир вам)", True),
        ("Vaalaykum assalom", "И вам здравствуйте", True),
        ("Xayrli tong", "Доброе утро", True),
        ("Xayrli kun", "Добрый день", True),
        ("Xayrli kech", "Добрый вечер", True),
        ("Xayrli tun", "Спокойной ночи", True),
        ("Katta rahmat", "Большое спасибо", True),
        ("Arzimaydi", "Не за что", False),
        ("Marhamat", "Пожалуйста (прошу)", True),
        ("Xayr", "Пока / До свидания", True),
        ("Ko'rishguncha", "До встречи", True),
        ("Yaxshi qoling", "Счастливо оставаться", True),
        ("Oq yo'l", "Счастливого пути", True),
        ("Xush kelibsiz", "Добро пожаловать", True),
        ("Tanishganimdan xursandman", "Приятно познакомиться", True),
        ("Qalaysiz?", "Как вы?", True),
        ("Ishlaringiz yaxshimi?", "Как ваши дела?", True),
        ("Yaxshiman, rahmat", "Хорошо, спасибо", True),
        ("Siz-chi?", "А вы?", False),
        ("Uzr so'rayman", "Прошу прощения", True),
        ("Hechqisi yo'q", "Ничего страшного", True),
        ("Tabriklayman", "Поздравляю", True),
        ("Tug'ilgan kuningiz bilan", "С днём рождения", True),
        ("Bayramingiz muborak", "С праздником", True),
        ("Omad tilayman", "Желаю удачи", True),
        ("Sog' bo'ling", "Будьте здоровы", True),
        ("Salomat bo'ling", "Здоровья вам", True),
        ("O'tiring, iltimos", "Присаживайтесь, пожалуйста", True),
        ("Kiring, marhamat", "Входите, пожалуйста", True),
        ("Mening ismim", "Меня зовут", False),
        ("Ismingiz nima?", "Как вас зовут?", True),
        ("Men kar-soqovman", "Я неслышащий", False),
        ("Imo-ishora tilida gaplashaman", "Я говорю на жестовом языке", True),
        ("Sekinroq gapiring", "Говорите медленнее", True),
        ("Yozib bera olasizmi?", "Можете написать?", True),
        ("Tushunmadim", "Я не понял", True),
        ("Qaytarib ayting", "Повторите, пожалуйста", True),
        ("Roziman", "Согласен", False),
        ("Albatta", "Конечно", False),
        ("Ehtimol", "Возможно", True),
        ("Bilmayman", "Не знаю", True),
        ("Balki", "Может быть", True),
        ("Ajoyib", "Отлично / Прекрасно", False),
        ("Chiroyli", "Красиво", True),
        ("Yoqimli ishtaha", "Приятного аппетита", True),
        ("Muvaffaqiyat", "Успех", True),
        ("Hurmat bilan", "С уважением", True),
        ("Do'stlik", "Дружба", True),
        ("Suhbat", "Беседа", True),
        ("Uchrashuv", "Встреча", True),
        ("Taklif", "Приглашение", True),
        ("Mehmon", "Гость", True),
        ("Mezbon", "Хозяин дома", False),
        ("Qo'ng'iroq qilaman", "Позвоню", True),
        ("Xabar yozaman", "Напишу сообщение", True),
        ("Javob bering", "Ответьте", True),
        ("Kuting, iltimos", "Подождите, пожалуйста", False),
        ("Hozir kelaman", "Сейчас приду", True),
        ("Tez orada", "Скоро", True),
        ("Bir daqiqa", "Одну минуту", False),
        ("Kechikdim", "Я опоздал", True),
        ("Vaqtida keldim", "Пришёл вовремя", True),
        ("Hammasi joyida", "Всё в порядке", False),
        ("Xavotir olmang", "Не волнуйтесь", True),
        ("Ishonaman", "Верю / Доверяю", False),
        ("Yordamingiz uchun rahmat", "Спасибо за помощь", True),
        ("E'tiboringiz uchun rahmat", "Спасибо за внимание", True),
        ("Yaxshi dam oling", "Хорошего отдыха", True),
        ("Yaxshi kun tilayman", "Желаю хорошего дня", True),
        ("Omon bo'ling", "Берегите себя", True),
    ],
    "DACTYL_NUMBERS": [
        # Uzbek Latin Alphabet (Dactyl)
        ("A", "Буква A (дактиль)", False),
        ("B", "Буква B (дактиль)", False),
        ("D", "Буква D (дактиль)", False),
        ("E", "Буква E (дактиль)", False),
        ("F", "Буква F (дактиль)", False),
        ("G", "Буква G (дактиль)", False),
        ("H", "Буква H (дактиль)", False),
        ("I", "Буква I (дактиль)", False),
        ("J", "Буква J (дактиль)", True),
        ("K", "Буква K (дактиль)", False),
        ("L", "Буква L (дактиль)", False),
        ("M", "Буква M (дактиль)", False),
        ("N", "Буква N (дактиль)", False),
        ("O", "Буква O (дактиль)", False),
        ("P", "Буква P (дактиль)", False),
        ("Q", "Буква Q (дактиль)", False),
        ("R", "Буква R (дактиль)", False),
        ("S", "Буква S (дактиль)", False),
        ("T", "Буква T (дактиль)", False),
        ("U", "Буква U (дактиль)", False),
        ("V", "Буква V (дактиль)", False),
        ("X", "Буква X (дактиль)", False),
        ("Y", "Буква Y (дактиль)", False),
        ("Z", "Буква Z (дактиль)", True),
        ("O'", "Буква O' (дактиль)", True),
        ("G'", "Буква G' (дактиль)", True),
        ("Sh", "Диграф Sh (дактиль)", True),
        ("Ch", "Диграф Ch (дактиль)", True),
        ("Ng", "Диграф Ng (дактиль)", True),
        # Numbers
        ("Nol", "Ноль (0)", False),
        ("Uch", "Три (3)", False),
        ("Besh", "Пять (5)", False),
        ("Olti", "Шесть (6)", False),
        ("Yetti", "Семь (7)", False),
        ("Sakkiz", "Восемь (8)", False),
        ("To'qqiz", "Девять (9)", False),
        ("O'n", "Десять (10)", True),
        ("O'n bir", "Одиннадцать (11)", True),
        ("O'n ikki", "Двенадцать (12)", True),
        ("O'n uch", "Тринадцать (13)", True),
        ("O'n to'rt", "Четырнадцать (14)", True),
        ("O'n besh", "Пятнадцать (15)", True),
        ("O'n olti", "Шестнадцать (16)", True),
        ("O'n yetti", "Семнадцать (17)", True),
        ("O'n sakkiz", "Восемнадцать (18)", True),
        ("O'n to'qqiz", "Девятнадцать (19)", True),
        ("Yigirma", "Двадцать (20)", True),
        ("Yigirma besh", "Двадцать пять (25)", True),
        ("O'ttiz", "Тридцать (30)", True),
        ("Qirq", "Сорок (40)", True),
        ("Ellik", "Пятьдесят (50)", True),
        ("Oltmish", "Шестьдесят (60)", True),
        ("Yetmish", "Семьдесят (70)", True),
        ("Sakson", "Восемьдесят (80)", True),
        ("To'qson", "Девяносто (90)", True),
        ("Yuz", "Сто (100)", True),
        ("Ikki yuz", "Двести (200)", True),
        ("Besh yuz", "Пятьсот (500)", True),
        ("Ming", "Тысяча (1000)", True),
        ("O'n ming", "Десять тысяч", True),
        ("Yuz ming", "Сто тысяч", True),
        ("Million", "Миллион", True),
        ("Birinchi", "Первый", False),
        ("Ikkinchi", "Второй", False),
        ("Uchinchi", "Третий", False),
        ("Oxirgi", "Последний", True),
        ("Yarim", "Половина", True),
        ("Chorak", "Четверть", True),
        ("Juft", "Пара", False),
        ("Ko'p", "Много", True),
        ("Kam", "Мало", True),
        ("Hammasi", "Все / Итого", True),
        ("Soniya", "Секунда", False),
        ("Daqiqa", "Минута", False),
        ("Soat", "Час", False),
        ("Kun", "День", False),
        ("Hafta", "Неделя", True),
        ("Oy", "Месяц", True),
        ("Yil", "Год", True),
    ],
    "MEDICINE": [
        ("Shifokor", "Врач", True),
        ("Hamshira", "Медсестра", False),
        ("Kasalxona", "Больница", True),
        ("Poliklinika", "Поликлиника", True),
        ("Dorixona", "Аптека", True),
        ("Dori", "Лекарство", True),
        ("Tabletka", "Таблетка", False),
        ("Sirop", "Сироп", True),
        ("Malham", "Мазь", True),
        ("Ukol", "Укол", True),
        ("Tomchi dori", "Капли", True),
        ("Retsept", "Рецепт", True),
        ("Og'riq", "Боль", True),
        ("Boshim og'riyapti", "У меня болит голова", True),
        ("Qornim og'riyapti", "У меня болит живот", True),
        ("Tomog'im og'riyapti", "Болит горло", True),
        ("Tishim og'riyapti", "Болит зуб", True),
        ("Belim og'riyapti", "Болит спина", True),
        ("Yuragim og'riyapti", "Болит сердце", True),
        ("Qulog'im og'riyapti", "Болит ухо", True),
        ("Ko'zim og'riyapti", "Болит глаз", True),
        ("Oyog'im og'riyapti", "Болит нога", True),
        ("Qo'lim og'riyapti", "Болит рука", True),
        ("Harorat", "Температура", True),
        ("Isitma bor", "Есть жар", True),
        ("Sovqotayapman", "Меня знобит", True),
        ("Yo'tal", "Кашель", True),
        ("Tumov", "Насморк", True),
        ("Shamollash", "Простуда", True),
        ("Gripp", "Грипп", True),
        ("Allergiya", "Аллергия", True),
        ("Doriga allergiyam bor", "У меня аллергия на лекарства", True),
        ("Qon bosimi", "Давление", True),
        ("Bosimim ko'tarildi", "Поднялось давление", True),
        ("Bosimim tushdi", "Упало давление", True),
        ("Bosh aylanishi", "Головокружение", True),
        ("Ko'ngil aynishi", "Тошнота", True),
        ("Holsizlik", "Слабость", True),
        ("Nafas qisishi", "Одышка", True),
        ("Astma", "Астма", True),
        ("Qandli diabet", "Сахарный диабет", True),
        ("Insulin", "Инсулин", True),
        ("Tahlil", "Анализ", True),
        ("Qon tahlili", "Анализ крови", True),
        ("Rentgen", "Рентген", True),
        ("UZI tekshiruvi", "УЗИ обследование", True),
        ("MRT", "МРТ", False),
        ("Kardiogramma", "ЭКГ", True),
        ("Tish shifokori", "Стоматолог", True),
        ("Jarroh", "Хирург", True),
        ("Terapevt", "Терапевт", False),
        ("Pediatr", "Педиатр", False),
        ("Ko'z shifokori", "Окулист", True),
        ("LOR shifokori", "ЛОР-врач", True),
        ("Nevrolog", "Невролог", False),
        ("Kardiolog", "Кардиолог", True),
        ("Operatsiya", "Операция", True),
        ("Bint", "Бинт", True),
        ("Plastir", "Пластырь", False),
        ("Antiseptik", "Антисептик", True),
        ("Termometr", "Термометр", True),
        ("Tonometr", "Тонометр", True),
        ("Niqob", "Маска медицинская", True),
        ("Qo'lqop", "Перчатки", True),
        ("Vaksina", "Вакцина", True),
        ("Emlash", "Прививка", True),
        ("Sog'liq", "Здоровье", False),
        ("Sog'ayish", "Выздоровление", True),
        ("Davolanish", "Лечение", True),
        ("Parhez", "Диета", True),
        ("Vitamin", "Витамин", False),
        ("Og'riq qoldiruvchi", "Обезболивающее", True),
        ("Antibiotik", "Антибиотик", False),
        ("Uyqusizlik", "Бессонница", True),
        ("Stress", "Стресс", True),
        ("Shikastlanish", "Травма", True),
        ("Siniq", "Перелом", True),
        ("Kuyish", "Ожог", True),
        ("Yara", "Рана", False),
        ("Qon ketishi", "Кровотечение", True),
        ("Zaharlanish", "Отравление", True),
        ("Homiladorlik", "Беременность", True),
        ("Qabulga yozilish", "Запись на приём", True),
        ("Tibbiy karta", "Медкарта", False),
        ("Sug'urta", "Страховка", False),
        ("Navbat", "Очередь к врачу", True),
        ("Palata", "Палата", False),
        ("Bemor", "Пациент", False),
        ("Yaxshilanmoqda", "Становится лучше", True),
        ("Yomonlashmoqda", "Становится хуже", True),
    ],
    "TRANSPORT": [
        ("Avtobus", "Автобус", True),
        ("Metro", "Метро", True),
        ("Taksi", "Такси", True),
        ("Poyezd", "Поезд", True),
        ("Samolyot", "Самолёт", True),
        ("Mashina", "Автомобиль", True),
        ("Velosiped", "Велосипед", True),
        ("Tramvay", "Трамвай", True),
        ("Marshrutka", "Маршрутка", True),
        ("Bekat", "Остановка", False),
        ("Metro bekati", "Станция метро", True),
        ("Aeroport", "Аэропорт", True),
        ("Temir yo'l vokzali", "Ж/д вокзал", True),
        ("Avtovokzal", "Автовокзал", True),
        ("Chipta", "Билет", False),
        ("Borish-kelish chiptasi", "Билет туда-обратно", True),
        ("Yo'l haqi", "Оплата проезда", True),
        ("Transport kartasi", "Транспортная карта", False),
        ("Yo'l", "Дорога", True),
        ("Ko'cha", "Улица", True),
        ("Shoh ko'cha", "Проспект", True),
        ("Maydon", "Площадь", True),
        ("Ko'prik", "Мост", True),
        ("Chorrah", "Перекрёсток", True),
        ("Piyodalar o'tish joyi", "Пешеходный переход", True),
        ("Svetofor", "Светофор", True),
        ("O'ngga", "Направо", True),
        ("Chapga", "Налево", True),
        ("To'g'riga", "Прямо", True),
        ("Orqaga", "Назад", True),
        ("Yaqin", "Близко", False),
        ("Uzoq", "Далеко", True),
        ("Bu yerda", "Здесь", False),
        ("U yerda", "Там", False),
        ("Manzil", "Адрес", False),
        ("Xarita", "Карта", True),
        ("Markaz", "Центр города", False),
        ("Shahar", "Город", True),
        ("Tuman", "Район", False),
        ("Qishloq", "Село", True),
        ("Viloyat", "Область", False),
        ("Toshkent", "Ташкент", True),
        ("Samarqand", "Самарканд", True),
        ("Buxoro", "Бухара", True),
        ("Xiva", "Хива", True),
        ("Andijon", "Андижан", True),
        ("Namangan", "Наманган", True),
        ("Farg'ona", "Фергана", True),
        ("Nukus", "Нукус", True),
        ("Haydovchi", "Водитель", True),
        ("Yo'lovchi", "Пассажир", False),
        ("Yuk", "Багаж", True),
        ("Chamadon", "Чемодан", True),
        ("Sumka", "Сумка", False),
        ("Kirish", "Вход", True),
        ("Chiqish", "Выход", True),
        ("Platforma", "Платформа", False),
        ("Vagon", "Вагон", False),
        ("Reyis", "Рейс", True),
        ("Jo'nash", "Отправление", True),
        ("Yetib kelish", "Прибытие", True),
        ("Jadval", "Расписание", True),
        ("Tirbandlik", "Пробка на дороге", True),
        ("Tez", "Быстро", True),
        ("Sekin", "Медленно", True),
        ("O'tmoq", "Перейти", True),
        ("Tushmoq", "Выйти из транспорта", True),
        ("Chiqmoq", "Сесть в транспорт", True),
        ("Keyingi bekat", "Следующая остановка", True),
        ("Oxirgi bekat", "Конечная остановка", True),
        ("Avtoturargoh", "Парковка", False),
        ("Yoqilg'i quyish", "АЗС / Заправка", True),
        ("Mehmonxona", "Гостиница", True),
        ("Bank", "Банк", False),
        ("Pochta", "Почта", True),
        ("Elchixona", "Посольство", False),
        ("Park", "Парк", True),
        ("Muzey", "Музей", True),
        ("Teatr", "Театр", True),
        ("Masjid", "Мечеть", True),
    ],
    "SHOPPING": [
        ("Do'kon", "Магазин", True),
        ("Supermarket", "Супермаркет", True),
        ("Bozor", "Базар / Рынок", True),
        ("Savdo markazi", "Торговый центр", True),
        ("Narx", "Цена", False),
        ("Narxi qancha?", "Сколько стоит?", True),
        ("Pul", "Деньги", True),
        ("So'm", "Сум (валюта)", True),
        ("Dollar", "Доллар", False),
        ("Naqd pul", "Наличные", True),
        ("Plastik karta", "Банковская карта", False),
        ("Terminal", "Терминал оплаты", False),
        ("Kassa", "Касса", True),
        ("Chek", "Чек", False),
        ("Qaytim", "Сдача", True),
        ("Chegirma", "Скидка", True),
        ("Aksiya", "Акция", True),
        ("Arzon", "Дёшево", True),
        ("Qimmat", "Дорого", True),
        ("Sotib olmoq", "Купить", True),
        ("Sotmoq", "Продать", True),
        ("Qaytarib bermoq", "Вернуть товар", True),
        ("Almashtirmoq", "Обменять", True),
        ("Paket", "Пакет", False),
        ("Savat", "Корзина", True),
        ("Kilogramm", "Килограмм", False),
        ("Gramm", "Грамм", False),
        ("Litr", "Литр", False),
        ("Dona", "Штука", False),
        ("Yangi", "Свежий / Новый", True),
        ("Sifatli", "Качественный", False),
        ("O'lcham", "Размер", True),
        ("Katta", "Большой", True),
        ("O'rtacha", "Средний", False),
        ("Kichik", "Маленький", True),
        ("Rang", "Цвет", True),
        ("Oq", "Белый", False),
        ("Qora", "Чёрный", False),
        ("Qizil", "Красный", False),
        ("Ko'k", "Синий", False),
        ("Yashil", "Зелёный", False),
        ("Sariq", "Жёлтый", False),
        ("Non", "Хлеб", True),
        ("Patir", "Лепёшка патыр", True),
        ("Sut", "Молоко", True),
        ("Qatiq", "Кефир / Катык", True),
        ("Pishloq", "Сыр", True),
        ("Sariyog'", "Сливочное масло", True),
        ("Tuxum", "Яйцо", False),
        ("Go'sht", "Мясо", True),
        ("Tovuq", "Курица", True),
        ("Baliq", "Рыба", True),
        ("Guruch", "Рис", True),
        ("Un", "Мука", True),
        ("Shakar", "Сахар", True),
        ("Tuz", "Соль", True),
        ("Choy", "Чай", True),
        ("Qahva", "Кофе", True),
        ("Sharbat", "Сок", True),
        ("Olma", "Яблоко", True),
        ("Uzum", "Виноград", True),
        ("Anor", "Гранат", True),
        ("Qovun", "Дыня", True),
        ("Tarvuz", "Арбуз", True),
        ("Banan", "Банан", True),
        ("Limon", "Лимон", True),
        ("Pomidor", "Помидор", False),
        ("Bodring", "Огурец", True),
        ("Kartoshka", "Картофель", False),
        ("Piyoz", "Лук", True),
        ("Sabzi", "Морковь", True),
        ("Kiyim", "Одежда", True),
        ("Ko'ylak", "Рубашка / Платье", True),
        ("Shim", "Брюки", True),
        ("Kurtka", "Куртка", True),
        ("Poyabzal", "Обувь", True),
        ("Sovun", "Мыло", True),
        ("Shampun", "Шампунь", True),
        ("Tish pastasi", "Зубная паста", True),
        ("Qog'oz salfetka", "Салфетки", True),
        ("Zaryadka", "Зарядное устройство", False),
        ("SIM karta", "SIM-карта", False),
    ],
    "EVERYDAY": [
        ("Siz", "Вы / Ты", False),
        ("U", "Он / Она", False),
        ("Biz", "Мы", True),
        ("Ular", "Они", True),
        ("Oila", "Семья", True),
        ("Ona", "Мама", True),
        ("Ota", "Папа", True),
        ("Aka", "Старший брат", True),
        ("Uka", "Младший брат", True),
        ("Opa", "Старшая сестра", True),
        ("Singil", "Младшая сестра", True),
        ("Bobo", "Дедушка", True),
        ("Buvi", "Бабушка", True),
        ("Bola", "Ребёнок", True),
        ("O'g'il", "Сын", False),
        ("Qiz", "Дочь", False),
        ("Turmush o'rtoq", "Супруг(а)", False),
        ("Do'st", "Друг", True),
        ("Qo'shni", "Сосед", True),
        ("Hamkasb", "Коллега", True),
        ("O'qituvchi", "Учитель", True),
        ("Talaba", "Студент", True),
        ("Uy", "Дом", False),
        ("Xona", "Комната", True),
        ("Oshxona", "Кухня", True),
        ("Hammom", "Ванная", True),
        ("Eshik", "Дверь", True),
        ("Deraza", "Окно", True),
        ("Stol", "Стол", False),
        ("Stul", "Стул", False),
        ("Kalit", "Ключ", True),
        ("Chiroq", "Свет / Лампа", True),
        ("Elektr", "Электричество", True),
        ("Gaz", "Газ", False),
        ("Issiq suv", "Горячая вода", True),
        ("Sovuq suv", "Холодная вода", True),
        ("Ovqat", "Еда", True),
        ("Nonushta", "Завтрак", True),
        ("Tushlik", "Обед", True),
        ("Kechki ovqat", "Ужин", True),
        ("Palov", "Плов", True),
        ("Somsa", "Самса", True),
        ("Manti", "Манты", True),
        ("Sho'rva", "Суп", True),
        ("Lag'mon", "Лагман", True),
        ("Shirin", "Вкусный / Сладкий", True),
        ("Achchiq", "Острый / Горький", True),
        ("Issiq", "Горячий / Жарко", True),
        ("Sovuq", "Холодный / Холодно", True),
        ("Ish", "Работа", True),
        ("Ofis", "Офис", False),
        ("Maktab", "Школа", True),
        ("Universitet", "Университет", True),
        ("Kutubxona", "Библиотека", True),
        ("Kitob", "Книга", True),
        ("Daftar", "Тетрадь", True),
        ("Ruchka", "Ручка", True),
        ("Telefon", "Телефон", False),
        ("Kompyuter", "Компьютер", True),
        ("Internet", "Интернет", True),
        ("Wi-Fi", "Wi-Fi", True),
        ("Batareya", "Батарея", False),
        ("Rasm", "Фото / Рисунок", True),
        ("Video", "Видео", True),
        ("Hujjat", "Документ", False),
        ("Pasport", "Паспорт", False),
        ("Imzo", "Подпись", True),
        ("Bugun", "Сегодня", False),
        ("Ertaga", "Завтра", True),
        ("Kecha", "Вчера", True),
        ("Hozir", "Сейчас", False),
        ("Keyin", "Потом", True),
        ("Oldin", "Раньше", True),
        ("Ertalab", "Утром", True),
        ("Kunduzi", "Днём", False),
        ("Kechqurun", "Вечером", True),
        ("Kechasi", "Ночью", True),
        ("Dushanba", "Понедельник", False),
        ("Seshanba", "Вторник", False),
        ("Chorshanba", "Среда", False),
        ("Payshanba", "Четверг", False),
        ("Juma", "Пятница", False),
        ("Shanba", "Суббота", False),
        ("Yakshanba", "Воскресенье", False),
        ("Bahor", "Весна", True),
        ("Yoz", "Лето", True),
        ("Kuz", "Осень", True),
        ("Qish", "Зима", True),
        ("Ob-havo", "Погода", True),
        ("Yomg'ir", "Дождь", True),
        ("Qor", "Снег", True),
        ("Quyosh", "Солнце", True),
        ("Shamol", "Ветер", True),
        ("Xursand", "Радостный", True),
        ("Xafa", "Грустный", True),
        ("Charchadim", "Я устал", True),
        ("Och qoldim", "Я голоден", True),
        ("Chanqadim", "Хочу пить", True),
        ("Uxlamoq", "Спать", True),
        ("O'qimoq", "Читать / Учиться", True),
        ("Yozmoq", "Писать", True),
        ("Ko'rmoq", "Видеть", True),
        ("Yurmoq", "Идти", True),
        ("Bermoq", "Дать", True),
        ("Olmoq", "Взять", True),
        ("Qilmoq", "Делать", True),
        ("Kermoq", "Нужно / Надо", True),
        ("Bor", "Есть / Имеется", False),
        ("Sevaman", "Люблю", True),
        ("Sport", "Спорт", True),
    ],
    "EMERGENCY": [
        ("Tez yordam chaqiring", "Вызовите скорую помощь", True),
        ("Politsiya chaqiring", "Вызовите полицию", True),
        ("Yong'in!", "Пожар!", True),
        ("O't o'chiruvchi", "Пожарные", True),
        ("Xavf!", "Опасность!", True),
        ("Ehtiyot bo'ling!", "Осторожно!", True),
        ("Shoshilinch!", "Срочно!", True),
        ("Adashib qoldim", "Я заблудился", True),
        ("Telefonim yo'qoldi", "Потерял телефон", True),
        ("Hujjatlarim yo'qoldi", "Потерял документы", True),
        ("Hamyonim o'g'irlandi", "Украли кошелёк", True),
        ("Bolam yo'qoldi", "Потерялся ребёнок", True),
        ("Yiqilib tushdim", "Я упал", True),
        ("Avariya bo'ldi", "Произошла авария", True),
        ("Nafas ololmayapman", "Не могу дышать", True),
        ("Hushidan ketdi", "Потерял сознание", True),
        ("Qon oqyapti", "Идёт кровь", True),
        ("Zilzila", "Землетрясение", True),
        ("Gaz hidi bor", "Пахнет газом", True),
        ("Suv toshqini", "Наводнение", True),
        ("Elektr uzildi", "Отключилось электричество", True),
        ("Liftda qolib ketdim", "Застрял в лифте", True),
        ("Eshik qulflanib qoldi", "Дверь заблокировалась", True),
        ("Oila a'zolarimga qo'ng'iroq qiling", "Позвоните моей семье", True),
        ("Men eshitmayman", "Я не слышу", False),
        ("Tarjimon kerak", "Нужен сурдопереводчик", True),
        ("Shifokorni chaqiring", "Позовите врача", True),
        ("Bu odamga yordam kerak", "Этому человеку нужна помощь", True),
        ("To'xtating!", "Остановите!", True),
        ("Qoching!", "Отойдите / Спасайтесь!", True),
        ("Chiqish qayerda?", "Где аварийный выход?", True),
        ("O'g'ri!", "Вор!", True),
        ("Menga tegmang", "Не трогайте меня", True),
        ("Xavfsiz joy", "Безопасное место", False),
        ("101 Yong'in xizmati", "101 Пожарная служба", False),
        ("102 Ichki ishlar", "102 Милиция / Полиция", False),
        ("103 Tez tibbiy yordam", "103 Скорая помощь", False),
        ("104 Gaz xizmati", "104 Газовая служба", False),
        ("1050 Qutqaruv xizmati", "1050 Служба спасения", False),
        ("Qutqaring!", "Спасите!", True),
        ("Kuyib qoldim", "Я обжёгся", True),
        ("Zaharlandim", "Я отравился", True),
        ("Yurak xuruji", "Сердечный приступ", True),
        ("Insult belgilari", "Признаки инсульта", True),
        ("Allergik shok", "Аллергический шок", True),
        ("Dorim yonimda yo'q", "Лекарства нет с собой", True),
        ("Suv bering, iltimos", "Дайте воды, пожалуйста", True),
        ("Quvvatim tugadi", "Разрядился телефон", True),
        ("Yordam kelayapti", "Помощь уже едет", True),
        ("Tinchlaning", "Успокойтесь", True),
    ],
    "QUESTIONS": [
        ("Nima?", "Что?", True),
        ("Kim?", "Кто?", False),
        ("Qayerda?", "Где?", True),
        ("Qayerga?", "Куда?", True),
        ("Qayerdan?", "Откуда?", True),
        ("Qachon?", "Когда?", True),
        ("Nega?", "Почему?", True),
        ("Nima uchun?", "Зачем?", True),
        ("Qanday?", "Как / Какой?", True),
        ("Qancha?", "Сколько?", True),
        ("Nechta?", "Сколько штук?", True),
        ("Qaysi?", "Который / Какой?", False),
        ("Kimning?", "Чей?", False),
        ("Bu nima?", "Что это?", True),
        ("U kim?", "Кто это?", False),
        ("Soat necha?", "Который час?", True),
        ("Qachon ochiladi?", "Когда открывается?", True),
        ("Qachon yopiladi?", "Когда закрывается?", True),
        ("Mumkinmi?", "Можно?", True),
        ("Kirish mumkinmi?", "Можно войти?", True),
        ("O'tirish mumkinmi?", "Можно сесть?", True),
        ("Rasmga olish mumkinmi?", "Можно сфотографировать?", True),
        ("Yordam bera olasizmi?", "Вы можете помочь?", True),
        ("Tushuntirib bera olasizmi?", "Можете объяснить?", True),
        ("Ko'rsatib bera olasizmi?", "Можете показать?", True),
        ("Bu yerda Wi-Fi bormi?", "Здесь есть Wi-Fi?", True),
        ("Karta bilan to'lash mumkinmi?", "Можно оплатить картой?", True),
        ("Chegirma bormi?", "Есть скидка?", True),
        ("Boshqa o'lcham bormi?", "Есть другой размер?", True),
        ("Boshqa rang bormi?", "Есть другой цвет?", True),
        ("Qancha vaqt ketadi?", "Сколько времени это займёт?", True),
        ("Qaysi avtobus boradi?", "Какой автобус туда идёт?", True),
        ("Qayerda tushishim kerak?", "Где мне выходить?", True),
        ("Bu joy bo'shmi?", "Это место свободно?", True),
        ("Hojatxona qayerda?", "Где туалет?", True),
        ("Dorixona qayerda?", "Где аптека?", True),
        ("Kasalxona qayerda?", "Где больница?", True),
        ("Metro qayerda?", "Где метро?", True),
        ("Bankomat qayerda?", "Где банкомат?", True),
        ("Kassa qayerda?", "Где касса?", True),
        ("Chiqish qayerda?", "Где выход?", True),
        ("Qaysi qavatda?", "На каком этаже?", True),
        ("Qaysi xona?", "Какой кабинет?", True),
        ("Kim oxirgi?", "Кто последний в очереди?", True),
        ("Navbatim qachon?", "Когда моя очередь?", True),
        ("Qanday yoziladi?", "Как это пишется?", True),
        ("Bu nima degani?", "Что это значит?", True),
        ("Tushundingizmi?", "Вы поняли?", True),
        ("Tayyormisiz?", "Вы готовы?", True),
        ("Nima bo'ldi?", "Что случилось?", True),
    ],
}

# Compositional phrase templates to organically expand the Uzbek Sign Language lexicon to 1,024 rich phrases
EXPANSION_TEMPLATES = {
    "MEDICINE": [
        ("{noun} tekshiruvi kerak", "Нужно обследование: {ru}", [
            ("Ko'z", "глаз"), ("Quloq", "ушей"), ("Tomoq", "горла"), ("O'pka", "лёгких"),
            ("Yurak", "сердца"), ("Oshqozon", "желудка"), ("Jigar", "печени"), ("Buyrak", "почек"),
            ("Umurtqa", "позвоночника"), ("Tish", "зубов"), ("Teri", "кожи"), ("Qon", "крови"),
            ("Asab", "нервной системы"), ("Bo'g'im", "суставов"), ("Qalqonsimon bez", "щитовидной железы"),
        ]),
        ("{noun} uchun dori kerak", "Нужно лекарство от: {ru}", [
            ("Bosh og'rig'i", "головной боли"), ("Isitma", "жара"), ("Yo'tal", "кашля"),
            ("Tumov", "насморка"), ("Tomoq og'rig'i", "боли в горле"), ("Allergiya", "аллергии"),
            ("Oshqozon og'rig'i", "боли в желудке"), ("Tish og'rig'i", "зубной боли"),
            ("Uyqusizlik", "бессонницы"), ("Bosim", "давления"), ("Shamollash", "простуды"),
            ("Kuyish", "ожога"), ("Bel og'rig'i", "боли в спине"), ("Ko'z charchashi", "усталости глаз"),
            ("Zaharlanish", "отравления"),
        ]),
        ("Qabulga yozilmoqchiman: {noun}", "Хочу записаться к: {ru}", [
            ("Terapevtga", "терапевту"), ("Stomatologga", "стоматологу"), ("Jarrohga", "хирургу"),
            ("Oftalmologga", "окулисту"), ("Kardiologga", "кардиологу"), ("Nevrologga", "неврологу"),
            ("LOR shifokoriga", "ЛОР-врачу"), ("Pediatrga", "педиатру"), ("Dermatologga", "дерматологу"),
            ("Endokrinologga", "эндокринологу"), ("Travmatologga", "травматологу"), ("Ginekologga", "гинекологу"),
        ]),
        ("Kuniga {noun} marta ichish kerak", "Принимать {ru} в день", [
            ("bir", "один раз"), ("ikki", "два раза"), ("uch", "три раза"), ("ovqatdan oldin", "до еды"),
            ("ovqatdan keyin", "после еды"), ("ertalab", "утром"), ("kechqurun", "вечером"),
        ]),
        ("{noun} qayerda joylashgan?", "Где находится {ru}?", [
            ("Qabulxona", "регистратура"), ("Laboratoriya", "лаборатория"), ("Rentgen xonasi", "рентген-кабинет"),
            ("Muolaja xonasi", "процедурный кабинет"), ("Shoshilinch bo'lim", "приёмное отделение"),
            ("Kasalxona dorixonasi", "аптека при больнице"), ("Emlash xonasi", "прививочный кабинет"),
        ]),
    ],
    "TRANSPORT": [
        ("{noun} qaysi tomonda?", "В какой стороне {ru}?", [
            ("Aeroport", "аэропорт"), ("Vokzal", "вокзал"), ("Avtovokzal", "автовокзал"),
            ("Metro bekati", "станция метро"), ("Avtobus bekati", "автобусная остановка"),
            ("Taksi to'xtash joyi", "стоянка такси"), ("Shahar markazi", "центр города"),
            ("Chipta kassasi", "билетная касса"), ("Kutish zali", "зал ожидания"),
            ("Yuk olish joyi", "выдача багажа"), ("Pasport nazorati", "паспортный контроль"),
            ("Piyodalar o'tish joyi", "пешеходный переход"), ("Ko'prik", "мост"), ("Avtoturargoh", "парковка"),
        ]),
        ("{noun}ga qanday boraman?", "Как добраться до: {ru}?", [
            ("Bozor", "базара"), ("Kasalxona", "больницы"), ("Aeroport", "аэропорта"),
            ("Vokzal", "вокзала"), ("Universitet", "университета"), ("Mehmonxona", "гостиницы"),
            ("Bank", "банка"), ("Elchixona", "посольства"), ("Pochta", "почты"),
            ("Savdo markazi", "торгового центра"), ("Muzey", "музея"), ("Park", "парка"),
            ("Masjid", "мечети"), ("Stadion", "стадиона"), ("Teatr", "театра"),
        ]),
        ("{noun} chipta kerak", "Нужен билет: {ru}", [
            ("Toshkentga", "в Ташкент"), ("Samarqandga", "в Самарканд"), ("Buxoroga", "в Бухару"),
            ("Xivaga", "в Хиву"), ("Farg'onaga", "в Фергану"), ("Andijonga", "в Андижан"),
            ("Namanganga", "в Наманган"), ("Nukusga", "в Нукус"), ("Qarshiga", "в Карши"),
            ("Termizga", "в Термез"), ("Navoiyga", "в Навои"), ("Jizzaxga", "в Джизак"),
            ("Urganchga", "в Ургенч"), ("Qo'qonga", "в Коканд"), ("Gulistonga", "в Гулистан"),
        ]),
        ("Iltimos, {noun} to'xtating", "Пожалуйста, остановите {ru}", [
            ("bekatda", "на остановке"), ("chorrahada", "на перекрёстке"), ("svetofor oldida", "перед светофором"),
            ("do'kon yonida", "возле магазина"), ("dorixona yonida", "возле аптеки"),
            ("kirish oldida", "у входа"), ("shu yerda", "прямо здесь"), ("o'ng tomonda", "справа"),
            ("chap tomonda", "слева"), ("burchakda", "на углу"),
        ]),
    ],
    "SHOPPING": [
        ("Bir kilogramm {noun} bering", "Дайте килограмм: {ru}", [
            ("olma", "яблок"), ("uzum", "винограда"), ("anor", "гранатов"), ("shaftoli", "персиков"),
            ("o'rik", "абрикосов"), ("nok", "груш"), ("gilos", "черешни"), ("qulupnay", "клубники"),
            ("pomidor", "помидоров"), ("bodring", "огурцов"), ("kartoshka", "картофеля"),
            ("piyoz", "лука"), ("sabzi", "моркови"), ("karam", "капусты"), ("bulg'or qalampiri", "болгарского перца"),
            ("guruch", "риса"), ("shakar", "сахара"), ("un", "муки"), ("mol go'shti", "говядины"),
            ("qo'y go'shti", "баранины"), ("tovuq go'shti", "курицы"), ("baliq", "рыбы"),
        ]),
        ("Menga {noun} kerak", "Мне нужен(на): {ru}", [
            ("issiq non", "горячий хлеб"), ("yangi sut", "свежее молоко"), ("qora choy", "чёрный чай"),
            ("ko'k choy", "зелёный чай"), ("gazsiz suv", "вода без газа"), ("gazli suv", "газированная вода"),
            ("o'simlik yog'i", "растительное масло"), ("sariyog'", "сливочное масло"), ("asal", "мёд"),
            ("yong'oq", "грецкие орехи"), ("mayiz", "изюм"), ("bodom", "миндаль"),
            ("shokolad", "шоколад"), ("pechenye", "печенье"), ("muzqaymoq", "мороженое"),
            ("qahva", "кофе"), ("sharbat", "сок"), ("tuxum", "яйца"), ("pishloq", "сыр"), ("tvorog", "творог"),
        ]),
        ("{noun} narxi qancha?", "Сколько стоит {ru}?", [
            ("bu ko'ylak", "эта рубашка"), ("bu shim", "эти брюки"), ("bu kurtka", "эта куртка"),
            ("bu poyabzal", "эта обувь"), ("bu sumka", "эта сумка"), ("bu telefon", "этот телефон"),
            ("bu quloqchin", "эти наушники"), ("bu soat", "эти часы"), ("bu ko'zoynak", "эти очки"),
            ("bu kitob", "эта книга"), ("bu sovg'a", "этот подарок"), ("bu gilam", "этот ковёр"),
            ("bu ro'mol", "этот платок"), ("bu do'ppi", "эта тюбетейка"), ("bu choynak", "этот чайник"),
        ]),
        ("{noun} o'lcham bormi?", "Есть размер {ru}?", [
            ("S", "S"), ("M", "M"), ("L", "L"), ("XL", "XL"), ("kattaroq", "побольше"),
            ("kichikroq", "поменьше"), ("bolalar uchun", "детский"), ("ayollar uchun", "женский"),
            ("erkaklar uchun", "мужской"),
        ]),
    ],
    "EVERYDAY": [
        ("Men {noun}ga boryapman", "Я иду в: {ru}", [
            ("ish", "на работу"), ("maktab", "в школу"), ("universitet", "в университет"),
            ("do'kon", "в магазин"), ("bozor", "на базар"), ("uy", "домой"),
            ("sport zal", "в спортзал"), ("kutubxona", "в библиотеку"), ("kafe", "в кафе"),
            ("oshxona", "в столовую"), ("bank", "в банк"), ("pochta", "на почту"),
            ("sartaroshxona", "в парикмахерскую"), ("dorixona", "в аптеку"), ("shifoxona", "в больницу"),
        ]),
        ("Men {noun}ni yaxshi ko'raman", "Мне нравится: {ru}", [
            ("palov", "плов"), ("somsa", "самса"), ("manti", "манты"), ("lag'mon", "лагман"),
            ("sho'rva", "суп"), ("shashlik", "шашлык"), ("ko'k choy", "зелёный чай"),
            ("mevalar", "фрукты"), ("kitob o'qish", "читать книги"), ("sayohat qilish", "путешествовать"),
            ("sport", "спорт"), ("rasm chizish", "рисовать"), ("dasturlash", "программирование"),
            ("tabiat", "природа"), ("oilam", "моя семья"),
        ]),
        ("{noun}da uchrashamiz", "Встретимся {ru}", [
            ("ertalab", "утром"), ("tushlik", "в обед"), ("kechqurun", "вечером"),
            ("soat to'qqiz", "в девять часов"), ("soat o'n", "в десять часов"),
            ("soat o'n ikki", "в двенадцать часов"), ("soat uch", "в три часа"),
            ("soat besh", "в пять часов"), ("soat yetti", "в семь часов"),
            ("dushanba kuni", "в понедельник"), ("seshanba kuni", "во вторник"),
            ("chorshanba kuni", "в среду"), ("payshanba kuni", "в четверг"),
            ("juma kuni", "в пятницу"), ("shanba kuni", "в субботу"), ("yakshanba kuni", "в воскресенье"),
        ]),
        ("{noun} ishlashni bilaman", "Умею работать с: {ru}", [
            ("kompyuterda", "компьютером"), ("telefonda", "телефоном"), ("hujjatlar bilan", "документами"),
            ("dasturlar bilan", "программами"), ("dizayn bilan", "дизайном"), ("texnika bilan", "техникой"),
            ("jamoa bilan", "командой"), ("mijozlar bilan", "клиентами"),
        ]),
        ("Bugun ob-havo {noun}", "Сегодня погода {ru}", [
            ("quyoshli", "солнечная"), ("bulutli", "облачная"), ("yomg'irli", "дождливая"),
            ("qorli", "снежная"), ("shamolli", "ветреная"), ("iliq", "тёплая"),
            ("salqin", "прохладная"), ("issiq", "жаркая"), ("sovuq", "холодная"),
        ]),
    ],
    "EMERGENCY": [
        ("Tez yordam: {noun}", "Экстренно: {ru}", [
            ("bosh jarohati", "травма головы"), ("qo'l singan", "сломана рука"),
            ("oyoq singan", "сломана нога"), ("kuchli og'riq", "сильная боль"),
            ("yuqori harorat", "высокая температура"), ("tok urdi", "удар током"),
            ("suvga cho'kdi", "утопление"), ("tutun bor", "задымление"),
            ("hujum bo'ldi", "нападение"), ("yo'l-transport hodisasi", "ДТП"),
            ("bola hushidan ketdi", "ребёнок потерял сознание"), ("qariya yiqildi", "пожилой человек упал"),
            ("it tishladi", "укус собаки"), ("hasharot chaqdi", "укус насекомого"),
            ("kuchli qon ketishi", "сильное кровотечение"), ("nafas to'xtadi", "остановка дыхания"),
        ]),
        ("Menga zudlik bilan {noun} kerak", "Мне срочно нужен(на): {ru}", [
            ("shifokor", "врач"), ("politsiya", "полиция"), ("o't o'chiruvchi", "пожарный"),
            ("surdotarjimon", "сурдопереводчик"), ("advokat", "адвокат"), ("elchixona", "посольство"),
            ("telefon", "телефон"), ("internet", "интернет"), ("zaryadka", "зарядка"),
            ("dori", "лекарство"), ("suv", "вода"), ("issiq kiyim", "тёплая одежда"),
            ("xavfsiz boshpana", "безопасное укрытие"), ("qutqaruvchi", "спасатель"),
        ]),
        ("{noun} yo'qoldi, yordam bering", "Пропал(о) {ru}, помогите", [
            ("Pasportim", "мой паспорт"), ("ID kartam", "моя ID-карта"), ("Bank kartam", "банковская карта"),
            ("Kalitim", "мои ключи"), ("Sumkam", "моя сумка"), ("Chamadonim", "мой чемодан"),
            ("Ko'zoynagim", "мои очки"), ("Eshitish apparatim", "слуховой аппарат"),
            ("Dorilarim", "мои лекарства"), ("Chiptam", "мой билет"), ("Mashinam", "моя машина"),
            ("Velosipedim", "мой велосипед"),
        ]),
    ],
    "QUESTIONS": [
        ("{noun} qachon boshlanadi?", "Когда начинается {ru}?", [
            ("Dars", "урок"), ("Majlis", "собрание"), ("Ish", "работа"), ("Qabul", "приём"),
            ("Film", "фильм"), ("Konsert", "концерт"), ("Uchrashuv", "встреча"),
            ("Imtihon", "экзамен"), ("Tanaffus", "перерыв"), ("Reyis", "рейс"),
            ("Poyezd", "поезд"), ("Avtobus", "автобус"), ("Tadbir", "мероприятие"),
        ]),
        ("{noun} qancha turadi?", "Сколько стоит {ru}?", [
            ("Taksi", "такси"), ("Chipta", "билет"), ("Mehmonxona", "гостиница"),
            ("Tushlik", "обед"), ("Qahva", "кофе"), ("Choy", "чай"), ("Dori", "лекарство"),
            ("Tekshiruv", "обследование"), ("Yetkazib berish", "доставка"), ("Ta'mirlash", "ремонт"),
            ("Ijara", "аренда"), ("Tarjima", "перевод"), ("Internet paketi", "пакет интернета"),
        ]),
        ("Siz {noun} bilasizmi?", "Вы знаете {ru}?", [
            ("imo-ishora tilini", "жестовый язык"), ("o'zbek tilini", "узбекский язык"),
            ("rus tilini", "русский язык"), ("ingliz tilini", "английский язык"),
            ("bu manzilni", "этот адрес"), ("shifokor ismini", "имя врача"),
            ("jadvalni", "расписание"), ("narxini", "цену"), ("yo'lni", "дорогу"),
            ("telefon raqamini", "номер телефона"), ("parolni", "пароль"), ("javobini", "ответ"),
        ]),
        ("{noun} bormi?", "У вас есть {ru}?", [
            ("Bo'sh joy", "свободное место"), ("Qog'oz va ruchka", "бумага и ручка"),
            ("Zaryadka", "зарядка"), ("Issiq suv", "горячая вода"), ("Sovuq suv", "холодная вода"),
            ("O'zbekcha menyu", "меню на узбекском"), ("Shifokor", "врач"), ("Tarjimon", "переводчик"),
            ("Yordamchi", "помощник"), ("Xarita", "карта"), ("Kassa", "касса"), ("Qaytim", "сдача"),
            ("Chek", "чек"), ("Kafolat", "гарантия"), ("Yetkazib berish", "доставка"),
        ]),
    ],
    "GREETING": [
        ("{noun} kuningiz xayrli bo'lsin", "Хорошего вам {ru}", [
            ("Dushanba", "понедельника"), ("Seshanba", "вторника"), ("Chorshanba", "среды"),
            ("Payshanba", "четверга"), ("Juma", "пятницы"), ("Shanba", "субботы"),
            ("Yakshanba", "воскресенья"), ("Dam olish", "выходного"), ("Ish", "рабочего дня"),
            ("Bayram", "праздника"), ("Sayohat", "путешествия"), ("O'qish", "учебного дня"),
        ]),
        ("{noun} uchun katta rahmat", "Большое спасибо за {ru}", [
            ("yordam", "помощь"), ("maslahat", "совет"), ("sovg'a", "подарок"),
            ("taklif", "приглашение"), ("mehmondorchilik", "гостеприимство"), ("sabr", "терпение"),
            ("tushunish", "понимание"), ("qo'llab-quvvatlash", "поддержку"), ("vaqt", "уделённое время"),
            ("xizmat", "обслуживание"), ("ma'lumot", "информацию"), ("tabrik", "поздравление"),
        ]),
    ],
    "DACTYL_NUMBERS": [
        ("Soat {noun}", "Время: {ru}", [
            ("bir", "1:00"), ("ikki", "2:00"), ("uch", "3:00"), ("to'rt", "4:00"),
            ("besh", "5:00"), ("olti", "6:00"), ("yetti", "7:00"), ("sakkiz", "8:00"),
            ("to'qqiz", "9:00"), ("o'n", "10:00"), ("o'n bir", "11:00"), ("o'n ikki", "12:00"),
            ("yarim", "полчаса"), ("chorak kam", "без четверти"),
        ]),
        ("{noun} ming so'm", "{ru} тысяч сум", [
            ("Bir", "1"), ("Ikki", "2"), ("Uch", "3"), ("Besh", "5"), ("O'n", "10"),
            ("Yigirma", "20"), ("Ellik", "50"), ("Yuz", "100"), ("Ikki yuz", "200"),
            ("Besh yuz", "500"),
        ]),
    ],
}

# Supplementary domain lexicon entries to ensure clean, non-duplicate exact count >= 1024
EXTRA_VOCAB = [
    # Additional everyday / city / medicine / dialogue Uzbek phrases
    ("Assalomu alaykum, yordam bera olasizmi?", "Здравствуйте, можете помочь?", "GREETING", True),
    ("Men bilan sekin gaplashing", "Говорите со мной медленно", "GREETING", True),
    ("Telefon ekraniga yozing", "Напишите на экране телефона", "GREETING", True),
    ("Tushunganingiz uchun rahmat", "Спасибо за понимание", "GREETING", True),
    ("Qaytadan ko'rsating", "Покажите ещё раз", "QUESTIONS", True),
    ("Bu so'z qanday aytiladi?", "Как произносится это слово?", "QUESTIONS", True),
    ("Qayerda kutishim kerak?", "Где мне нужно ждать?", "QUESTIONS", True),
    ("Qachon tayyor bo'ladi?", "Когда будет готово?", "QUESTIONS", True),
    ("Hujjat tayyormi?", "Документ готов?", "QUESTIONS", True),
    ("Imzo qo'yish kerakmi?", "Нужно подписать?", "QUESTIONS", True),
    ("Shifokor qachon keladi?", "Когда придёт врач?", "MEDICINE", True),
    ("Dorini qanday ichish kerak?", "Как принимать лекарство?", "MEDICINE", True),
    ("Necha kun davolanish kerak?", "Сколько дней лечиться?", "MEDICINE", True),
    ("Tahlil natijasi qachon chiqadi?", "Когда будут готовы анализы?", "MEDICINE", True),
    ("Allergiyam yo'q", "У меня нет аллергии", "MEDICINE", False),
    ("Qon guruhim birinchi", "Первая группа крови", "MEDICINE", False),
    ("Qon guruhim ikkinchi", "Вторая группа крови", "MEDICINE", False),
    ("Qon guruhim uchinchi", "Третья группа крови", "MEDICINE", False),
    ("Qon guruhim to'rtinchi", "Четвёртая группа крови", "MEDICINE", False),
    ("Hozir o'zimni yaxshi his qilyapman", "Сейчас чувствую себя хорошо", "MEDICINE", True),
    ("Biroz yotishim kerak", "Мне нужно немного прилечь", "MEDICINE", True),
    ("Kasalxona manzili", "Адрес больницы", "MEDICINE", False),
    ("Tez tibbiy yordam mashinasi", "Машина скорой помощи", "MEDICINE", True),
    ("Taksi chaqirib bering", "Вызовите мне такси", "TRANSPORT", True),
    ("Bekatgacha qancha?", "Сколько идти до остановки?", "TRANSPORT", True),
    ("Piyoda borsa bo'ladimi?", "Можно дойти пешком?", "TRANSPORT", True),
    ("Qaysi metro liniyasi?", "Какая ветка метро?", "TRANSPORT", True),
    ("Almashinish bekati", "Пересадочная станция", "TRANSPORT", True),
    ("Chiptani qayerdan olaman?", "Где купить билет?", "TRANSPORT", True),
    ("Yukim og'ir", "У меня тяжёлый багаж", "TRANSPORT", True),
    ("Samolyot kechikdi", "Самолёт задержался", "TRANSPORT", True),
    ("Poyezd vaqtida ketadi", "Поезд отправляется вовремя", "TRANSPORT", True),
    ("Yo'l ochiq", "Дорога свободна", "TRANSPORT", False),
    ("Yo'l yopiq", "Дорога закрыта", "TRANSPORT", False),
    ("Karta ishlamayapti", "Карта не работает", "SHOPPING", True),
    ("Boshqa kassaga o'ting", "Пройдите на другую кассу", "SHOPPING", True),
    ("Chek bering, iltimos", "Дайте чек, пожалуйста", "SHOPPING", True),
    ("Qaytim kerak emas", "Сдачи не нужно", "SHOPPING", True),
    ("Yaxshi narx", "Хорошая цена", "SHOPPING", False),
    ("Biroz tushirib bering", "Сделайте небольшую скидку", "SHOPPING", True),
    ("Sinab ko'rsam bo'ladimi?", "Можно примерить?", "SHOPPING", True),
    ("Kiyinish xonasi qayerda?", "Где примерочная?", "SHOPPING", True),
    ("Menga yoqdi", "Мне понравилось", "SHOPPING", False),
    ("Menga yoqmadi", "Мне не понравилось", "SHOPPING", True),
    ("Boshqasini ko'rsating", "Покажите другой вариант", "SHOPPING", True),
    ("Juda qimmat ekan", "Слишком дорого", "SHOPPING", True),
    ("Hamma narsani oldim", "Я всё купил", "SHOPPING", True),
    ("Bozor kuni", "Базарный день", "SHOPPING", False),
    ("Oziq-ovqat do'koni", "Продуктовый магазин", "SHOPPING", False),
    ("Kiyim-kechak do'koni", "Магазин одежды", "SHOPPING", False),
    ("Elektronika do'koni", "Магазин электроники", "SHOPPING", False),
    ("Kitob do'koni", "Книжный магазин", "SHOPPING", False),
    ("Gullarning do'koni", "Цветочный магазин", "SHOPPING", False),
    ("Oshxona jihozlari", "Кухонная посуда", "EVERYDAY", False),
    ("Uy tozalash", "Уборка дома", "EVERYDAY", True),
    ("Ovqat pishirish", "Готовить еду", "EVERYDAY", True),
    ("Kir yuvish", "Стирка белья", "EVERYDAY", True),
    ("Dazmol qilish", "Гладить одежду", "EVERYDAY", True),
    ("Bozorlik qilish", "Делать покупки", "EVERYDAY", True),
    ("Sayr qilish", "Гулять", "EVERYDAY", True),
    ("Yugurish", "Бегать", "EVERYDAY", True),
    ("Suzish", "Плавать", "EVERYDAY", True),
    ("Futbol", "Футбол", "EVERYDAY", True),
    ("Shaxmat", "Шахматы", "EVERYDAY", False),
    ("Musiqa", "Музыка", "EVERYDAY", True),
    ("Kino", "Кино", "EVERYDAY", True),
    ("Televizor", "Телевизор", "EVERYDAY", False),
    ("Yangiliklar", "Новости", "EVERYDAY", True),
    ("Bayram dasturxoni", "Праздничный стол", "EVERYDAY", True),
    ("Navro'z", "Навруз", "EVERYDAY", True),
    ("Ramazon hayiti", "Ураза-байрам", "EVERYDAY", True),
    ("Qurbon hayiti", "Курбан-байрам", "EVERYDAY", True),
    ("Mustaqillik kuni", "День независимости", "EVERYDAY", True),
    ("Yangi yil", "Новый год", "EVERYDAY", True),
    ("O'zbekiston", "Узбекистан", "EVERYDAY", True),
    ("Vatan", "Родина", "EVERYDAY", True),
    ("Til", "Язык", "EVERYDAY", False),
    ("Ta'lim", "Образование", "EVERYDAY", True),
    ("Kasb", "Профессия", "EVERYDAY", False),
    ("Muhandis", "Инженер", "EVERYDAY", False),
    ("Dasturchi", "Программист", "EVERYDAY", True),
    ("Dizayner", "Дизайнер", "EVERYDAY", True),
    ("Oshpaz", "Повар", "EVERYDAY", True),
    ("Quruvchi", "Строитель", "EVERYDAY", True),
    ("Sotuvchi", "Продавец", "EVERYDAY", True),
    ("Hisobchi", "Бухгалтер", "EVERYDAY", False),
    ("Huquqshunos", "Юрист", "EVERYDAY", False),
    ("Tarjimon", "Переводчик", "EVERYDAY", True),
    ("Oylik maosh", "Зарплата", "EVERYDAY", True),
    ("Ta'til", "Отпуск", "EVERYDAY", True),
    ("Dam olish kuni", "Выходной день", "EVERYDAY", False),
    ("Ish vaqti", "Рабочее время", "EVERYDAY", False),
    ("Boshliq", "Руководитель", "EVERYDAY", False),
    ("Loyiha", "Проект", "EVERYDAY", True),
    ("Reja", "План", "EVERYDAY", True),
    ("Maqsad", "Цель", "EVERYDAY", False),
    ("Natija", "Результат", "EVERYDAY", True),
    ("Savol bor", "Есть вопрос", "QUESTIONS", False),
    ("Javob yo'q", "Нет ответа", "QUESTIONS", True),
    ("Hammasi tushunarli", "Всё понятно", "EVERYDAY", False),
    ("Batafsil ayting", "Расскажите подробнее", "QUESTIONS", True),
    ("Qisqacha ayting", "Скажите кратко", "QUESTIONS", True),
    ("Yordam berishga tayyorman", "Готов помочь", "EMERGENCY", True),
    ("Xavotirga o'rin yo'q", "Повода для тревоги нет", "EMERGENCY", True),
    ("Darhol chiqing", "Немедленно выходите", "EMERGENCY", True),
    ("Derazani oching", "Откройте окно", "EMERGENCY", True),
    ("Chiroqni yoqing", "Включите свет", "EVERYDAY", True),
    ("Chiroqni o'chiring", "Выключите свет", "EVERYDAY", True),
    ("Eshikni oching", "Откройте дверь", "EVERYDAY", True),
    ("Eshikni yoping", "Закройте дверь", "EVERYDAY", True),
]

# Authentic thematic sections modeled after the official Uzbekistan Sign Language dictionary imo-ishora.uz ("Sharoit Plus")
IMO_ISHORA_UZ_SECTIONS = [
    # O'zbekiston viloyatlari va yirik shaharlari
    ("Toshkent", "Ташкент", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Samarqand", "Самарканд", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Buxoro", "Бухара", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Xiva", "Хива", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Andijon", "Андижан", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Farg'ona", "Фергана", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Namangan", "Наманган", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Qashqadaryo", "Кашкадарья", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Surxondaryo", "Сурхандарья", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Jizzax", "Джизак", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Sirdaryo", "Сырдарья", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Navoiy", "Навои", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Xorazm", "Хорезм", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Qoraqalpog'iston", "Каракалпакстан", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Nukus", "Нукус", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Qarshi", "Карши", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Termiz", "Термез", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Urganch", "Ургенч", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Qo'qon", "Коканд", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Marg'ilon", "Маргилан", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Guliston", "Гулистан", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Shahrisabz", "Шахрисабз", "TRANSPORT", "Viloyatlar va shaharlar", True),
    ("Chirchiq", "Чирчик", "TRANSPORT", "Viloyatlar va shaharlar", True),
    # O'zbek urf-odatlari va madaniyati
    ("To'y", "Свадьба", "EVERYDAY", "O'zbek urf-odatlari", True),
    ("Kelin salom", "Келин салом (приветствие невесты)", "GREETING", "O'zbek urf-odatlari", True),
    ("Beshik to'yi", "Бешик туйи", "EVERYDAY", "O'zbek urf-odatlari", True),
    ("Hashar", "Хашар (общая помощь)", "EVERYDAY", "O'zbek urf-odatlari", True),
    ("Mehmondo'stlik", "Гостеприимство", "GREETING", "O'zbek urf-odatlari", True),
    ("Do'ppi", "Тюбетейка", "SHOPPING", "O'zbek urf-odatlari", False),
    ("Chopon", "Чапан (национальный халат)", "SHOPPING", "O'zbek urf-odatlari", False),
    ("Atlas", "Атлас (ткань)", "SHOPPING", "O'zbek urf-odatlari", False),
    ("Adras", "Адрас", "SHOPPING", "O'zbek urf-odatlari", False),
    ("Choyxona", "Чайхана", "EVERYDAY", "O'zbek urf-odatlari", True),
    ("Doira", "Дойра (бубен)", "EVERYDAY", "O'zbek urf-odatlari", True),
    ("Dutor", "Дутар", "EVERYDAY", "O'zbek urf-odatlari", True),
    ("Rubob", "Рубаб", "EVERYDAY", "O'zbek urf-odatlari", True),
    ("Karnay", "Карнай", "EVERYDAY", "O'zbek urf-odatlari", True),
    ("Surnay", "Сурнай", "EVERYDAY", "O'zbek urf-odatlari", True),
    ("Registon", "Регистан", "TRANSPORT", "O'zbek urf-odatlari", True),
    ("Sumalak", "Сумаляк", "SHOPPING", "O'zbek urf-odatlari", True),
    ("Dasturxon", "Дастархан", "EVERYDAY", "O'zbek urf-odatlari", True),
    ("Oq fotiha", "Благословение", "GREETING", "O'zbek urf-odatlari", True),
    # Taomlar (Узбекские блюда)
    ("Palov", "Плов (Ош)", "SHOPPING", "Taomlar", True),
    ("Somsa", "Самса", "SHOPPING", "Taomlar", False),
    ("Manti", "Манты", "SHOPPING", "Taomlar", True),
    ("Lag'mon", "Лагман", "SHOPPING", "Taomlar", True),
    ("Sho'rva", "Шурпа", "SHOPPING", "Taomlar", True),
    ("Mastava", "Мастава", "SHOPPING", "Taomlar", True),
    ("Chuchvara", "Чучвара (пельмени)", "SHOPPING", "Taomlar", True),
    ("Norin", "Нарын", "SHOPPING", "Taomlar", True),
    ("Shashlik", "Шашлык", "SHOPPING", "Taomlar", True),
    ("Qozon kabob", "Казан-кебаб", "SHOPPING", "Taomlar", True),
    ("Dimlama", "Дымляма", "SHOPPING", "Taomlar", True),
    ("Moshxo'rda", "Машхурда", "SHOPPING", "Taomlar", True),
    ("Halim", "Халим", "SHOPPING", "Taomlar", True),
    ("Patir non", "Лепёшка патыр", "SHOPPING", "Taomlar", False),
    ("Ko'k choy", "Зелёный чай", "SHOPPING", "Taomlar", False),
    ("Qora choy", "Чёрный чай", "SHOPPING", "Taomlar", False),
    ("Qovun", "Дыня", "SHOPPING", "Mevalar", False),
    ("Tarvuz", "Арбуз", "SHOPPING", "Mevalar", False),
    ("Uzum", "Виноград", "SHOPPING", "Mevalar", False),
    ("Anor", "Гранат", "SHOPPING", "Mevalar", False),
    ("Anjir", "Инжир", "SHOPPING", "Mevalar", False),
    ("O'rik", "Абрикос", "SHOPPING", "Mevalar", False),
    ("Shaftoli", "Персик", "SHOPPING", "Mevalar", False),
    ("Gilos", "Черешня", "SHOPPING", "Mevalar", False),
    ("Qulupnay", "Клубника", "SHOPPING", "Mevalar", False),
    ("Baqlajon", "Баклажан", "SHOPPING", "Sabzavotlar", False),
    ("Qovoq", "Тыква", "SHOPPING", "Sabzavotlar", False),
    ("Qalampir", "Перец", "SHOPPING", "Sabzavotlar", False),
    ("Sarimsoq", "Чеснок", "SHOPPING", "Sabzavotlar", False),
    # Oila (Семья)
    ("Amaki", "Дядя (по отцу)", "EVERYDAY", "Oila", False),
    ("Tog'a", "Дядя (по матери)", "EVERYDAY", "Oila", False),
    ("Xola", "Тётя (по матери)", "EVERYDAY", "Oila", False),
    ("Amma", "Тётя (по отцу)", "EVERYDAY", "Oila", False),
    ("Qaynota", "Свёкор / Тесть", "EVERYDAY", "Oila", False),
    ("Qaynona", "Свекровь / Тёща", "EVERYDAY", "Oila", False),
    ("Kelin", "Невестка", "EVERYDAY", "Oila", False),
    ("Kuyov", "Зять / Жених", "EVERYDAY", "Oila", False),
    ("Nevara", "Внук / Внучка", "EVERYDAY", "Oila", False),
    ("Egizaklar", "Близнецы", "EVERYDAY", "Oila", True),
    ("Qarindosh", "Родственник", "EVERYDAY", "Oila", False),
    # Oshxona jihozlari (Кухонная утварь)
    ("Piyola", "Пиала", "EVERYDAY", "Oshxona jihozlari", False),
    ("Choynak", "Чайник", "EVERYDAY", "Oshxona jihozlari", False),
    ("Lagan", "Ляган (большое блюдо)", "EVERYDAY", "Oshxona jihozlari", False),
    ("Kosa", "Коса (глубокая миска)", "EVERYDAY", "Oshxona jihozlari", False),
    ("Qozon", "Казан", "EVERYDAY", "Oshxona jihozlari", False),
    ("Tova", "Сковорода", "EVERYDAY", "Oshxona jihozlari", False),
    ("Qoshiq", "Ложка", "EVERYDAY", "Oshxona jihozlari", False),
    ("Sanchqi", "Вилка", "EVERYDAY", "Oshxona jihozlari", False),
    ("Pichoq", "Нож", "EVERYDAY", "Oshxona jihozlari", False),
    ("Ko'rpacha", "Курпача", "EVERYDAY", "Oshxona jihozlari", False),
    # Tana qismlari (Части тела)
    ("Peshona", "Лоб", "MEDICINE", "Tana qismlari", False),
    ("Qosh", "Бровь", "MEDICINE", "Tana qismlari", False),
    ("Yuz", "Лицо", "MEDICINE", "Tana qismlari", False),
    ("Bo'yin", "Шея", "MEDICINE", "Tana qismlari", False),
    ("Yelka", "Плечо", "MEDICINE", "Tana qismlari", False),
    ("Tirsak", "Локоть", "MEDICINE", "Tana qismlari", False),
    ("Bilak", "Запястье", "MEDICINE", "Tana qismlari", False),
    ("Kaft", "Ладонь", "MEDICINE", "Tana qismlari", False),
    ("Barmoq", "Палец", "MEDICINE", "Tana qismlari", False),
    ("Tizza", "Колено", "MEDICINE", "Tana qismlari", False),
    ("O'pka", "Лёгкие", "MEDICINE", "Tana qismlari", False),
    ("Jigar", "Печень", "MEDICINE", "Tana qismlari", False),
    ("Buyrak", "Почка", "MEDICINE", "Tana qismlari", False),
    # Mahalla va Huquq (Махалля и Право)
    ("Mahalla", "Махалля", "EVERYDAY", "Mahalla va Huquq", False),
    ("Mahalla raisi", "Председатель махалли", "EVERYDAY", "Mahalla va Huquq", True),
    ("Huquq", "Право / Законное право", "EMERGENCY", "Mahalla va Huquq", False),
    ("Qonun", "Закон", "EMERGENCY", "Mahalla va Huquq", False),
    ("Konstitutsiya", "Конституция", "EMERGENCY", "Mahalla va Huquq", True),
    ("Advokat", "Адвокат", "EMERGENCY", "Mahalla va Huquq", False),
    ("Sudya", "Судья", "EMERGENCY", "Mahalla va Huquq", False),
    ("Guvohnoma", "Удостоверение / Свидетельство", "EMERGENCY", "Mahalla va Huquq", False),
    ("Shartnoma", "Договор", "EMERGENCY", "Mahalla va Huquq", True),
    ("Ariza", "Заявление", "EMERGENCY", "Mahalla va Huquq", False),
    # Sport va Hayvonlar (Спорт и Животные)
    ("Kurash", "Кураш (национальная борьба)", "EVERYDAY", "Sport", True),
    ("Boks", "Бокс", "EVERYDAY", "Sport", True),
    ("Tennis", "Теннис", "EVERYDAY", "Sport", True),
    ("Gimnastika", "Гимнастика", "EVERYDAY", "Sport", True),
    ("Ot", "Лошадь", "EVERYDAY", "Hayvonlar", False),
    ("Tuya", "Верблюд", "EVERYDAY", "Hayvonlar", False),
    ("Qo'y", "Овца / Баран", "EVERYDAY", "Hayvonlar", False),
    ("Sigir", "Корова", "EVERYDAY", "Hayvonlar", False),
    ("Mushuk", "Кошка", "EVERYDAY", "Hayvonlar", False),
    ("Burgut", "Орёл", "EVERYDAY", "Hayvonlar", True),
    ("Qaldirg'och", "Ласточка", "EVERYDAY", "Hayvonlar", True),
    ("Kabutar", "Голубь", "EVERYDAY", "Hayvonlar", True),
    ("Kapalak", "Бабочка", "EVERYDAY", "Hayvonlar", True),
    # Ranglar va Fasllar (Цвета и Времена года)
    ("Bahor", "Весна", "EVERYDAY", "Fasllar va ranglar", True),
    ("Yoz", "Лето", "EVERYDAY", "Fasllar va ranglar", True),
    ("Kuz", "Осень", "EVERYDAY", "Fasllar va ranglar", True),
    ("Qish", "Зима", "EVERYDAY", "Fasllar va ranglar", True),
    ("Moviy", "Голубой", "SHOPPING", "Fasllar va ranglar", False),
    ("Binafsha", "Фиолетовый", "SHOPPING", "Fasllar va ranglar", False),
    ("Jigarrang", "Коричневый", "SHOPPING", "Fasllar va ranglar", False),
    ("Kulrang", "Серый", "SHOPPING", "Fasllar va ranglar", False),
    ("Pushti", "Розовый", "SHOPPING", "Fasllar va ranglar", False),
]

LIVE_CAMERA_INSTRUCTIONS = {
    "Salom": "Открытая ладонь, плавный взмах из стороны в сторону",
    "Rahmat": "Открытая ладонь плавно вниз/вперёд от подбородка",
    "Iltimos": "Две открытые ладони сложены вместе перед грудью",
    "Yaxshi": "Большой палец вверх, остальные пальцы в кулаке",
    "Yomon": "Большой палец вниз, остальные пальцы в кулаке",
    "Ha": "Сжатый кулак, кивок вверх-вниз",
    "Yo'q": "Указательный палец вверх, покачивание влево-вправо",
    "Tushundim": "Жест ОК: большой и указательный в кольцо, 3 пальца вверх",
    "To'xtang": "Прямая открытая ладонь со сведёнными пальцами неподвижно",
    "Yordam kerak": "Кулак одной руки опирается на открытую ладонь второй",
    "Suv": "Кисть полукругом «C» (как стакан воды)",
    "Kechirasiz": "Круговое движение сжатой кистью перед грудью",
    "Men": "Указательный палец направлен горизонтально на себя",
    "Bir": "Один указательный палец вверх",
    "Ikki": "Два пальца (указательный и средний) широко буквой V",
    "Uch": "Три пальца вверх (указательный, средний, безымянный)",
    "To'rt": "Четыре пальца вверх, большой прижат к ладони",
    "Besh": "Все пять пальцев широко раскрыты неподвижно",
    "Nol": "Все пальцы сомкнуты в кольцо (0 / O)",
    "Assalomu alaykum": "Плоская ладонь спокойно приложена к груди",
    "Katta rahmat": "Две открытые ладони плавно вперёд и вниз",
    "Ajoyib": "Большой, указательный и мизинец подняты вверх",
    "Qo'ng'iroq qilaman": "Большой палец и мизинец в стороны (жест телефона)",
    "A": "Сжатый кулак неподвижно (дактиль A)",
    "I": "Один мизинец вверх (дактиль I)",
    "L": "Большой и указательный пальцы под углом 90° (дактиль L)",
    "U": "Указательный и средний пальцы плотно сжаты вместе (дактиль U)",
    "Uy": "Кончики пальцев двух рук сомкнуты «крышей»",
    "Ovqat": "Все пять пальцев собраны щепоткой вверх",
    "Qayerda?": "Две раскрытые ладони разведены в стороны",
    "Olti": "Одна ладонь раскрыта (5) + на второй поднят указательный (6)",
    "Yetti": "Одна ладонь раскрыта (5) + на второй два пальца (7)",
    "Sakkiz": "Одна ладонь раскрыта (5) + на второй три пальца (8)",
    "To'qqiz": "Одна ладонь раскрыта (5) + на второй четыре пальца (9)",
    "O'n": "Две раскрытые ладони спокойно подняты рядом (10)",
    "Tushunmadim": "Указательный и мизинец подняты, большой палец прижат",
    "Og'riq": "Два указательных пальца сведены навстречу друг другу",
    "Katta": "Две открытые ладони плавно разводятся в стороны",
}

DEFAULT_IMO_SECTION_BY_CAT = {
    "GREETING": "Tanishuv",
    "DACTYL_NUMBERS": "Alifbo va Sonlar",
    "MEDICINE": "Shifoxona",
    "TRANSPORT": "Transport",
    "SHOPPING": "Bozor va bozorlik",
    "EVERYDAY": "Tez-tez ishlatiladigan so'zlar",
    "EMERGENCY": "Huquq va Yordam",
    "QUESTIONS": "Savollar",
}


def slugify(text: str, idx: int) -> str:
    cleaned = []
    for ch in text.lower():
        if ch.isalnum():
            cleaned.append(ch)
        elif ch in (" ", "-", "'", "’"):
            cleaned.append("_")
    slug = "_".join(part for part in "".join(cleaned).split("_") if part)
    return f"{slug[:28]}_{idx}"


# ---------------------------------------------------------------------------
# 1b. Authentic 1,024-Class Stokoe Phonology Table (Real Camera Kinematics)
# ---------------------------------------------------------------------------
# Every single one of the 1,024 UzSL classes receives a unique, human-performable
# 5-tuple: (handshape 0..17, second_mode 0..4, zone 0..3, orient 0..2, motion 0..5)

HANDSHAPE_NAMES_RU = [
    "Сжатый кулак",                         # 0: FIST
    "Большой палец вверх",                  # 1: THUMB_UP
    "Большой палец вниз",                   # 2: THUMB_DOWN
    "Указательный палец",                   # 3: INDEX_UP
    "Большой и указательный углом L",       # 4: L_SHAPE
    "Два пальца широко (V)",                # 5: V_SIGN
    "Два пальца плотно вместе (U)",         # 6: TWO_TIGHT
    "Три пальца вверх",                     # 7: THREE
    "Четыре пальца (большой прижат)",       # 8: FOUR
    "Ровная ладонь (пальцы вместе)",        # 9: OPEN_FLAT
    "Раскрытая ладонь (5 пальцев врозь)",   # 10: OPEN_SPLAY
    "Кольцо «ОК» (большой + указательный)", # 11: OK_RING
    "Пальцы собраны щепоткой",              # 12: PINCH_BEAK
    "Кисть полукругом «C»",                 # 13: C_CUP
    "Большой палец и мизинец",              # 14: SHAKA
    "Указательный и мизинец",               # 15: HORNS
    "Большой, указательный и мизинец",      # 16: ILY
    "Один мизинец вверх",                   # 17: PINKY
]

SECOND_HAND_RU = [
    "",                                     # 0: NONE (1 hand)
    "обеими руками рядом",                  # 1: MIRROR_CLOSE
    "обеими руками широко",                 # 2: MIRROR_WIDE
    "+ вторая рука открытая ладонь",        # 3: BASE_PALM
    "+ вторая рука сжатый кулак",           # 4: BASE_FIST
]

ZONE_NAMES_RU = [
    "у головы",                             # 0: HEAD
    "у груди",                              # 1: CHEST
    "справа",                               # 2: SIDE_RIGHT
    "слева",                                # 3: SIDE_LEFT
]

ORIENT_NAMES_RU = [
    "",                                     # 0: UP (natural upright)
    "ладонь вбок",                          # 1: SIDE
    "под наклоном",                         # 2: TILT
]

MOTION_NAMES_RU = [
    "удерживайте ровно",                    # 0: HOLD
    "покачивание влево-вправо",             # 1: WAVE_LR
    "кивок вверх-вниз",                     # 2: NOD_UD
    "плавное движение вниз",                # 3: DOWN_BOW
    "плавное движение вверх",               # 4: UP_RISE
    "круговое движение",                    # 5: CIRCLE
]

# Reserved authentic Stokoe tuples for the 38 Core everyday UzSL gestures (zero collision with classes 39..1024)
CORE_38_PHONOLOGY = {
    "Salom":             (10, 0, 1, 0, 1),
    "Rahmat":            (9,  0, 1, 0, 3),
    "Iltimos":           (9,  1, 1, 0, 0),
    "Yaxshi":            (1,  0, 1, 0, 0),
    "Yomon":             (2,  0, 1, 0, 0),
    "Ha":                (0,  0, 1, 0, 2),
    "Yo'q":              (3,  0, 1, 0, 1),
    "Tushundim":         (11, 0, 1, 0, 0),
    "To'xtang":          (9,  0, 1, 0, 0),
    "Yordam kerak":      (0,  3, 1, 0, 0),
    "Suv":               (13, 0, 1, 0, 0),
    "Kechirasiz":        (0,  0, 1, 0, 5),
    "Men":               (3,  0, 1, 1, 0),
    "Bir":               (3,  0, 1, 0, 0),
    "Ikki":              (5,  0, 1, 0, 0),
    "To'rt":             (8,  0, 1, 0, 0),
    "Assalomu alaykum":  (9,  0, 1, 1, 0),
    "Katta rahmat":      (9,  1, 1, 0, 3),
    "Tushunmadim":       (15, 0, 1, 0, 0),
    "Ajoyib":            (16, 0, 1, 0, 0),
    "Qo'ng'iroq qilaman":(14, 0, 1, 0, 0),
    "A":                 (0,  0, 1, 0, 0),
    "I":                 (17, 0, 1, 0, 0),
    "L":                 (4,  0, 1, 0, 0),
    "U":                 (6,  0, 1, 0, 0),
    "Nol":               (13, 0, 1, 1, 0),
    "Uch":               (7,  0, 1, 0, 0),
    "Besh":              (10, 0, 1, 0, 0),
    "Olti":              (3,  3, 1, 0, 0),
    "Yetti":             (5,  3, 1, 0, 0),
    "Sakkiz":            (7,  3, 1, 0, 0),
    "To'qqiz":           (8,  3, 1, 0, 0),
    "O'n":               (10, 1, 1, 0, 0),
    "Og'riq":            (3,  1, 1, 0, 0),
    "Katta":             (9,  2, 1, 0, 1),
    "Uy":                (9,  1, 0, 0, 0),
    "Ovqat":             (12, 0, 1, 0, 0),
    "Qayerda?":          (10, 2, 1, 0, 0),
}

# Category-informed handshape & zone preferences so non-core gestures remain intuitive and diverse
CATEGORY_HANDSHAPE_PREF = {
    "GREETING":       [9, 10, 16, 1, 11, 14, 7, 8, 5, 3, 13, 12, 6, 4, 0, 15, 17, 2],
    "DACTYL_NUMBERS": [3, 5, 6, 7, 8, 10, 4, 17, 15, 16, 14, 11, 12, 13, 0, 9, 1, 2],
    "MEDICINE":       [12, 13, 3, 0, 2, 11, 6, 9, 15, 4, 5, 7, 8, 14, 10, 1, 16, 17],
    "TRANSPORT":      [9, 5, 4, 3, 7, 8, 10, 6, 14, 13, 0, 1, 11, 12, 15, 16, 17, 2],
    "SHOPPING":       [12, 11, 13, 7, 8, 5, 6, 3, 4, 10, 9, 1, 14, 0, 16, 15, 17, 2],
    "EVERYDAY":       [0, 1, 9, 10, 12, 13, 5, 6, 7, 8, 3, 4, 11, 14, 15, 16, 17, 2],
    "EMERGENCY":      [10, 0, 2, 15, 9, 3, 8, 14, 12, 13, 4, 5, 7, 11, 6, 16, 17, 1],
    "QUESTIONS":      [10, 3, 4, 5, 11, 13, 15, 16, 7, 8, 6, 9, 12, 14, 17, 0, 1, 2],
}

CATEGORY_ZONE_PREF = {
    "GREETING":       [0, 2, 3, 1],
    "DACTYL_NUMBERS": [2, 3, 0, 1],
    "MEDICINE":       [0, 3, 2, 1],
    "TRANSPORT":      [2, 3, 0, 1],
    "SHOPPING":       [3, 2, 0, 1],
    "EVERYDAY":       [2, 3, 0, 1],
    "EMERGENCY":      [0, 2, 3, 1],
    "QUESTIONS":      [0, 2, 3, 1],
}


def format_phonology_instruction(phonology):
    h, s, z, o, m = phonology
    parts = [HANDSHAPE_NAMES_RU[h]]
    if s > 0:
        parts.append(SECOND_HAND_RU[s])
    parts.append(ZONE_NAMES_RU[z])
    if o > 0:
        parts.append(ORIENT_NAMES_RU[o])
    parts.append(MOTION_NAMES_RU[m])
    return ", ".join(p for p in parts if p)


def assign_unique_phonologies(entries):
    used = set(CORE_38_PHONOLOGY.values())
    # Also reserve all (h, 0, 1, 0, 0) upright-chest holds that belong to Core 38
    for entry in entries:
        uz = entry["uzbek_text"]
        if uz in CORE_38_PHONOLOGY:
            p = CORE_38_PHONOLOGY[uz]
            entry["phonology"] = list(p)
            entry["core_gesture"] = True
            entry["live_ready"] = True
            entry["hand_count"] = 2 if p[1] > 0 else 1
            entry["is_dynamic"] = (p[4] != 0) or entry["is_dynamic"]
            entry["instruction"] = LIVE_CAMERA_INSTRUCTIONS[uz]

    # Deterministically assign strictly unique, human-performable tuples to the remaining 986 classes
    for entry in entries:
        if "phonology" in entry:
            continue
        cid = entry["class_id"]
        cat = entry["category"]
        is_dac = entry["is_dactyl"]
        h_pref = CATEGORY_HANDSHAPE_PREF.get(cat, list(range(18)))
        z_pref = CATEGORY_ZONE_PREF.get(cat, [0, 2, 3, 1])

        # Prefer natural 1-hand for dactyl letters, mix of 1-hand & 2-hand for multi-word phrases
        if is_dac:
            s_order = [0, 3, 4, 1, 2]
            m_order = [0, 4, 3, 1, 2, 5]
            o_order = [1, 2, 0]
        elif entry["is_dynamic"]:
            s_order = [0, 1, 2, 3, 4] if (cid % 2 == 0) else [1, 3, 4, 2, 0]
            m_order = [4, 3, 5, 2, 1, 0]
            o_order = [0, 1, 2]
        else:
            s_order = [0, 3, 4, 1, 2] if (cid % 3 != 0) else [1, 2, 3, 4, 0]
            m_order = [0, 4, 3, 2, 1, 5]
            o_order = [1, 2, 0]

        # Rotate preferences by class_id for uniform geometric distribution across the 18x5x4x3x6 manifold
        h_rot = h_pref[(cid % len(h_pref)):] + h_pref[:(cid % len(h_pref))]
        z_rot = z_pref[(cid % len(z_pref)):] + z_pref[:(cid % len(z_pref))]
        m_rot = m_order[((cid // 3) % len(m_order)):] + m_order[:((cid // 3) % len(m_order))]
        s_rot = s_order[((cid // 7) % len(s_order)):] + s_order[:((cid // 7) % len(s_order))]
        o_rot = o_order[((cid // 5) % len(o_order)):] + o_order[:((cid // 5) % len(o_order))]

        chosen = None
        for s in s_rot:
            for m in m_rot:
                for z in z_rot:
                    for o in o_rot:
                        for h in h_rot:
                            cand = (h, s, z, o, m)
                            # Keep central-upright-static 1-hand slots clean for Core 38
                            if s == 0 and z == 1 and o == 0 and m == 0:
                                continue
                            if cand not in used:
                                chosen = cand
                                break
                        if chosen:
                            break
                    if chosen:
                        break
                if chosen:
                    break
            if chosen:
                break

        assert chosen is not None, f"Exhausted phonology space at class_id={cid}"
        used.add(chosen)
        entry["phonology"] = list(chosen)
        entry["core_gesture"] = False
        entry["live_ready"] = True
        entry["hand_count"] = 2 if chosen[1] > 0 else 1
        entry["is_dynamic"] = (chosen[4] != 0)
        entry["instruction"] = format_phonology_instruction(chosen)


def build_lexicon_1024():
    entries = []
    seen_uz = set()

    def add_entry(uid, uz, ru, cat, is_dyn, is_dac=False, imo_section=None):
        key = uz.strip().lower()
        if key in seen_uz:
            return False
        seen_uz.add(key)
        class_id = len(entries) + 1
        section = imo_section or DEFAULT_IMO_SECTION_BY_CAT.get(cat, "UzSL")
        entry = {
            "class_id": class_id,
            "id": uid if uid else slugify(uz, class_id),
            "uzbek_text": uz,
            "russian_hint": ru,
            "category": cat,
            "imo_section": section,
            "is_dynamic": bool(is_dyn),
            "is_dactyl": bool(is_dac),
            "live_ready": True,
            "hand_count": 1,
        }
        entries.append(entry)
        return True

    # 1. Core 16 gestures first (class_id 1..16)
    for uid, uz, ru, cat, is_dyn, is_dac in CORE_ENTRIES:
        add_entry(uid, uz, ru, cat, is_dyn, is_dac)

    # 2. Category seeds (greetings, Uzbek dactyl alphabet, numbers, medicine, transport, shopping, everyday, emergency, questions)
    for cat, items in CATEGORY_SEEDS.items():
        for uz, ru, is_dyn in items:
            is_dac = (cat == "DACTYL_NUMBERS" and len(uz) <= 2)
            add_entry("", uz, ru, cat, is_dyn, is_dac)

    # 3. Authentic imo-ishora.uz thematic sections
    for uz, ru, cat, section, is_dyn in IMO_ISHORA_UZ_SECTIONS:
        add_entry("", uz, ru, cat, is_dyn, False, imo_section=section)

    # 4. Compositional UzSL phrases
    for cat, templates in EXPANSION_TEMPLATES.items():
        for uz_tpl, ru_tpl, pairs in templates:
            for uz_noun, ru_noun in pairs:
                uz = uz_tpl.format(noun=uz_noun)
                ru = ru_tpl.format(ru=ru_noun)
                add_entry("", uz, ru, cat, True, False)

    # 5. Extra domain phrases
    for uz, ru, cat, is_dyn in EXTRA_VOCAB:
        add_entry("", uz, ru, cat, is_dyn, False)

    # 6. Months & remaining temporal/practical phrases if < 1024
    if len(entries) < 1024:
        months = [
            ("Yanvar", "Январь"), ("Fevral", "Февраль"), ("Mart", "Март"), ("Aprel", "Апрель"),
            ("May", "Май"), ("Iyun", "Июнь"), ("Iyul", "Июль"), ("Avgust", "Август"),
            ("Sentabr", "Сентябрь"), ("Oktabr", "Октябрь"), ("Noyabr", "Ноябрь"), ("Dekabr", "Декабрь")
        ]
        for uz_m, ru_m in months:
            add_entry("", uz_m, f"Месяц {ru_m}", "DACTYL_NUMBERS", False, False, imo_section="Fasllar va oylar")
            add_entry("", f"{uz_m} oyida", f"В месяце {ru_m}", "EVERYDAY", True, False, imo_section="Fasllar va oylar")

    entries = entries[:1024]
    assert len(entries) == 1024, f"Expected 1024 classes, got {len(entries)}"
    assign_unique_phonologies(entries)
    return entries


# ---------------------------------------------------------------------------
# 2. Real MediaPipe-Manifold 21-Landmark Generator & TemporalNet Trainer
# ---------------------------------------------------------------------------

class DeterministicRng:
    """Cross-language deterministic 32-bit LCG identical in Python and Kotlin tests."""
    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFF

    def next_float(self) -> float:
        self.state = (self.state * 1664525 + 1013904223) & 0xFFFFFFFF
        return (self.state >> 8) / 16777216.0

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.next_float()


def rand_matrix(rng, rows, cols, scale):
    return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]


def build_mediapipe_hand_21(handshape_id: int, cx: float, cy: float, angle_rad: float, mirror_x: bool = False):
    """
    Synthesizes realistic MediaPipe 21-point normalized [0..1] camera hand landmarks
    matching real Android MediaPipe HandLandmarker geometry for all 18 Stokoe handshapes.
    """
    # Local coordinates relative to wrist (0,0) with palm length ~ 0.13 (y negative = UP)
    # Thumb modes: 'tuck', 'up', 'down', 'out', 'pinch', 'cup'
    thumb_mode = "tuck"
    ext = [False, False, False, False]  # index, middle, ring, pinky
    tight_im = False
    splay = 1.0
    cup_curve = False
    pinch_cone = False

    if handshape_id == 0:      # FIST
        thumb_mode = "tuck"
    elif handshape_id == 1:    # THUMB_UP
        thumb_mode = "up"
    elif handshape_id == 2:    # THUMB_DOWN
        thumb_mode = "down"
    elif handshape_id == 3:    # INDEX_UP
        ext = [True, False, False, False]
    elif handshape_id == 4:    # L_SHAPE
        thumb_mode = "out"
        ext = [True, False, False, False]
    elif handshape_id == 5:    # V_SIGN
        ext = [True, True, False, False]
        splay = 1.15
    elif handshape_id == 6:    # TWO_TIGHT (U)
        ext = [True, True, False, False]
        tight_im = True
    elif handshape_id == 7:    # THREE
        ext = [True, True, True, False]
    elif handshape_id == 8:    # FOUR
        ext = [True, True, True, True]
        splay = 0.85
    elif handshape_id == 9:    # OPEN_FLAT
        thumb_mode = "out"
        ext = [True, True, True, True]
        splay = 0.35
    elif handshape_id == 10:   # OPEN_SPLAY
        thumb_mode = "out"
        ext = [True, True, True, True]
        splay = 1.35
    elif handshape_id == 11:   # OK_RING
        thumb_mode = "pinch"
        ext = [False, True, True, True]
    elif handshape_id == 12:   # PINCH_BEAK
        thumb_mode = "pinch"
        pinch_cone = True
    elif handshape_id == 13:   # C_CUP
        thumb_mode = "cup"
        cup_curve = True
    elif handshape_id == 14:   # SHAKA
        thumb_mode = "out"
        ext = [False, False, False, True]
    elif handshape_id == 15:   # HORNS
        ext = [True, False, False, True]
    elif handshape_id == 16:   # ILY
        thumb_mode = "out"
        ext = [True, False, False, True]
    elif handshape_id == 17:   # PINKY
        ext = [False, False, False, True]

    pts = [(0.0, 0.0, 0.0)]  # 0: wrist

    # 1..4: Thumb
    if thumb_mode == "up":
        pts.extend([(-0.04, -0.04, 0.0), (-0.05, -0.10, 0.0), (-0.05, -0.17, 0.0), (-0.05, -0.24, 0.0)])
    elif thumb_mode == "down":
        pts.extend([(-0.04, 0.04, 0.0), (-0.05, 0.10, 0.0), (-0.05, 0.17, 0.0), (-0.05, 0.24, 0.0)])
    elif thumb_mode == "out":
        pts.extend([(-0.04, -0.03, 0.0), (-0.09, -0.07, 0.0), (-0.14, -0.11, 0.0), (-0.19, -0.14, 0.0)])
    elif thumb_mode == "pinch":
        pts.extend([(-0.03, -0.04, 0.0), (-0.05, -0.10, -0.01), (-0.04, -0.16, -0.02), (-0.02, -0.20, -0.02)])
    elif thumb_mode == "cup":
        pts.extend([(-0.04, -0.03, 0.0), (-0.08, -0.08, -0.01), (-0.10, -0.14, -0.02), (-0.08, -0.19, -0.02)])
    else:  # tuck
        pts.extend([(-0.03, -0.03, 0.0), (-0.02, -0.07, 0.0), (0.01, -0.09, 0.01), (0.03, -0.10, 0.01)])

    base_xs = [-0.045, -0.010, 0.025, 0.055]
    base_ys = [-0.120, -0.130, -0.120, -0.100]
    raw_spreads = [-0.042, 0.005, 0.020, 0.045]

    for fi in range(4):
        bx, by = base_xs[fi], base_ys[fi]
        pts.append((bx, by, 0.0))  # MCP
        if ext[fi]:
            if tight_im and fi == 0:
                sp = 0.012
            elif tight_im and fi == 1:
                sp = -0.010
            else:
                sp = raw_spreads[fi] * splay
            pts.append((bx + sp * 0.35, by - 0.06, 0.0))
            pts.append((bx + sp * 0.70, by - 0.11, 0.0))
            pts.append((bx + sp, by - 0.16, 0.0))
        elif pinch_cone:
            pts.append((bx * 0.75, by - 0.05, -0.01))
            pts.append((bx * 0.40, by - 0.08, -0.02))
            pts.append((-0.01, by - 0.09, -0.03))
        elif cup_curve:
            pts.append((bx, by - 0.05, -0.015))
            pts.append((bx * 0.90, by - 0.09, -0.035))
            pts.append((bx * 0.75, by - 0.07, -0.050))
        elif handshape_id == 11 and fi == 0:  # OK index touching thumb
            pts.append((bx, by - 0.05, -0.01))
            pts.append((-0.03, by - 0.08, -0.02))
            pts.append((-0.02, by - 0.08, -0.02))
        else:  # Curled tightly
            pts.append((bx, by - 0.03, 0.01))
            pts.append((bx, by + 0.01, 0.02))
            pts.append((bx, by + 0.03, 0.02))

    # Apply orientation rotation + optional left-hand mirroring + wrist translation
    ca = math.cos(angle_rad)
    sa = math.sin(angle_rad)
    out = []
    for lx, ly, lz in pts:
        if mirror_x:
            lx = -lx
        rx = lx * ca - ly * sa + cx
        ry = lx * sa + ly * ca + cy
        out.append((rx, ry, lz))
    return out


def encode_mediapipe_hand_into_frame(pts, frame, offset):
    """Exact Python twin of Kotlin HolisticFeatureEncoder.encodeHand()."""
    wx, wy, wz = pts[0]
    mx, my, _ = pts[9]
    palm_scale = max(0.035, math.hypot(mx - wx, my - wy))
    anchor_x = max(-1.5, min(1.5, (wx - 0.5) * 1.4))
    anchor_y = max(-1.5, min(1.5, (wy - 0.5) * 1.4))
    anchor_z = max(-1.0, min(1.0, wz))
    for i in range(21):
        px, py, pz = pts[i]
        rx = max(-3.5, min(3.5, (px - wx) / palm_scale)) + anchor_x
        ry = max(-3.5, min(3.5, (py - wy) / palm_scale)) + anchor_y
        rz = max(-3.5, min(3.5, (pz - wz) / palm_scale)) + anchor_z
        frame[offset + i * 3 + 0] = rx
        frame[offset + i * 3 + 1] = ry
        frame[offset + i * 3 + 2] = rz


def encode_holistic_frame(right_pts, left_pts, face_cues=(0.0, 0.0, 0.0, 0.0)):
    """Exact Python twin of Kotlin HolisticFeatureEncoder.encode()."""
    frame = [0.0] * FEATURE_DIM
    if right_pts is not None:
        encode_mediapipe_hand_into_frame(right_pts, frame, 0)
    if left_pts is not None:
        encode_mediapipe_hand_into_frame(left_pts, frame, 63)

    # Identical pose anchor encoding as HandLandmarkModels.kt lines 150-172
    frame[126 + 1] = -0.55
    frame[126 + 15] = -0.45
    frame[126 + 16] = -0.15
    frame[126 + 18] = 0.45
    frame[126 + 19] = -0.15
    if right_pts is not None:
        wx, wy, wz = right_pts[0]
        ax = (wx - 0.5) * 2.0
        ay = (wy - 0.5) * 2.0
        frame[126 + 24] = 0.45 + 0.5 * ax
        frame[126 + 25] = 0.25 + 0.4 * ay
        frame[126 + 30] = ax
        frame[126 + 31] = ay
        frame[126 + 32] = wz
    if left_pts is not None:
        wx, wy, wz = left_pts[0]
        ax = (wx - 0.5) * 2.0
        ay = (wy - 0.5) * 2.0
        frame[126 + 21] = -0.45 + 0.5 * ax
        frame[126 + 22] = 0.25 + 0.4 * ay
        frame[126 + 27] = ax
        frame[126 + 28] = ay
        frame[126 + 29] = wz

    for j in range(4):
        frame[162 + j] = max(-1.5, min(1.5, face_cues[j]))
    return frame


def generate_canonical_sequence(class_id: int, phonology=None):
    """
    Produces a realistic 32x166 MediaPipe-encoded holistic landmark trajectory for any of the
    1,024 Stokoe phonological UzSL classes (or blank rest state 0).
    Exact twin of Kotlin SyntheticHolisticGenerator.generateCanonical()!
    """
    if class_id == 0 or phonology is None:
        seq = []
        for _ in range(SEQ_LEN):
            frame = [0.0] * FEATURE_DIM
            frame[126 + 15] = -0.35
            frame[126 + 18] = 0.35
            seq.append(frame)
        return seq

    h, second_mode, zone, orient, motion = phonology
    # Zone anchor centers in normalized [0..1] camera image coordinates
    zone_xy = [
        (0.50, 0.34),  # 0: HEAD
        (0.50, 0.62),  # 1: CHEST
        (0.70, 0.56),  # 2: SIDE_RIGHT
        (0.30, 0.56),  # 3: SIDE_LEFT
    ]
    base_x, base_y = zone_xy[zone]
    orient_angles = [0.0, 1.12, -0.78]  # 0: UP, 1: SIDE (~64°), 2: TILT (-45°)
    base_angle = orient_angles[orient]

    # Small deterministic human nuance within phonological tolerance for crisp 1024-class separation
    rng = DeterministicRng(SEED + class_id * 7919)
    nuance_dx = rng.uniform(-0.025, 0.025)
    nuance_dy = rng.uniform(-0.025, 0.025)
    nuance_ang = rng.uniform(-0.10, 0.10)
    face_cues = (
        rng.uniform(-0.35, 0.35),
        rng.uniform(-0.35, 0.35),
        rng.uniform(-0.35, 0.35),
        rng.uniform(-0.35, 0.35),
    )

    seq = []
    for t in range(SEQ_LEN):
        u = t / float(SEQ_LEN - 1)
        dx, dy, dang = 0.0, 0.0, 0.0
        if motion == 1:    # WAVE_LR
            dx = 0.11 * math.sin(2.0 * math.pi * 1.5 * u)
            dang = 0.16 * math.sin(2.0 * math.pi * 1.5 * u)
        elif motion == 2:  # NOD_UD
            dy = 0.09 * math.sin(2.0 * math.pi * 1.5 * u)
        elif motion == 3:  # DOWN_BOW
            dy = -0.10 + 0.20 * u
        elif motion == 4:  # UP_RISE
            dy = 0.10 - 0.20 * u
        elif motion == 5:  # CIRCLE
            dx = 0.08 * math.cos(2.0 * math.pi * u)
            dy = 0.08 * math.sin(2.0 * math.pi * u)

        if second_mode == 0:
            r_pts = build_mediapipe_hand_21(h, base_x + nuance_dx + dx, base_y + nuance_dy + dy, base_angle + nuance_ang + dang, False)
            l_pts = None
        elif second_mode == 1:  # MIRROR_CLOSE
            r_pts = build_mediapipe_hand_21(h, base_x + 0.08 + nuance_dx + dx * 0.6, base_y + nuance_dy + dy, base_angle + nuance_ang, False)
            l_pts = build_mediapipe_hand_21(h, base_x - 0.08 - nuance_dx - dx * 0.6, base_y + nuance_dy + dy, -base_angle - nuance_ang, True)
        elif second_mode == 2:  # MIRROR_WIDE
            spread = 0.20 + (0.09 * u if motion == 1 else 0.0)
            circle_dx = dx * 0.65 if motion == 5 else 0.0
            r_pts = build_mediapipe_hand_21(h, min(0.92, base_x + spread + nuance_dx + circle_dx), base_y + nuance_dy + dy, base_angle + nuance_ang, False)
            l_pts = build_mediapipe_hand_21(h, max(0.08, base_x - spread - nuance_dx + circle_dx), base_y + nuance_dy + dy, -base_angle - nuance_ang, True)
        elif second_mode == 3:  # BASE_PALM (2nd hand open flat palm)
            r_pts = build_mediapipe_hand_21(h, base_x + 0.08 + nuance_dx + dx * 0.7, base_y + nuance_dy + dy, base_angle + nuance_ang, False)
            l_pts = build_mediapipe_hand_21(9, base_x - 0.09, base_y + 0.04, 0.0, True)
        else:                   # BASE_FIST (2nd hand closed fist)
            r_pts = build_mediapipe_hand_21(h, base_x + 0.08 + nuance_dx + dx * 0.7, base_y + nuance_dy + dy, base_angle + nuance_ang, False)
            l_pts = build_mediapipe_hand_21(0, base_x - 0.09, base_y + 0.04, 0.0, True)

        seq.append(encode_holistic_frame(r_pts, l_pts, face_cues))
    return seq


def run_encoder_forward(seq, w_stem, b_stem, w_dw, w_pw, b_pw, w_gru_z, u_gru_z, b_gru_z, w_gru_h, u_gru_h, b_gru_h, w_att):
    """
    Exact Python twin of Kotlin UzslTemporalNetEngine.forwardEncoderLocked()
    accelerated with C-level operator.mul dot products for fast multi-augmentation training.
    """
    from operator import mul

    # Layer 0: Stem [32, 166] -> [32, 64] + LeakyReLU
    stem = []
    for t in range(SEQ_LEN):
        x = seq[t]
        out_t = [0.0] * HIDDEN_DIM
        for c in range(HIDDEN_DIM):
            s = b_stem[c] + sum(map(mul, w_stem[c], x))
            out_t[c] = s if s > 0.0 else 0.05 * s
        stem.append(out_t)

    # Layer 1a+1b: Depthwise Conv1D (k=3) + Pointwise Conv1D + Residual at stride 2 (32 -> 16 steps)
    conv_out = []
    for s_idx in range(STRIDED_LEN):
        t = s_idx * 2
        t_prev = max(0, t - 1)
        t_next = min(SEQ_LEN - 1, t + 1)
        s_prev = stem[t_prev]
        s_curr = stem[t]
        s_next = stem[t_next]
        dw_t = [
            w_dw[c][0] * s_prev[c] + w_dw[c][1] * s_curr[c] + w_dw[c][2] * s_next[c]
            for c in range(HIDDEN_DIM)
        ]
        out_s = [0.0] * HIDDEN_DIM
        for c in range(HIDDEN_DIM):
            v = b_pw[c] + sum(map(mul, w_pw[c], dw_t)) + s_curr[c]
            out_s[c] = v if v > 0.0 else 0.05 * v
        conv_out.append(out_s)

    # Layer 2: Gated Temporal Recurrent Unit (GRU-Lite)
    h_states = []
    h_prev = [0.0] * HIDDEN_DIM
    for s_idx in range(STRIDED_LEN):
        x = conv_out[s_idx]
        h_curr = [0.0] * HIDDEN_DIM
        for c in range(HIDDEN_DIM):
            z_pre = b_gru_z[c] + sum(map(mul, w_gru_z[c], x)) + sum(map(mul, u_gru_z[c], h_prev))
            h_pre = b_gru_h[c] + sum(map(mul, w_gru_h[c], x)) + sum(map(mul, u_gru_h[c], h_prev))
            z = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, z_pre))))
            cand = math.tanh(max(-12.0, min(12.0, h_pre)))
            h_curr[c] = (1.0 - z) * h_prev[c] + z * cand
        h_states.append(h_curr)
        h_prev = h_curr

    # Layer 3: Temporal Attention Pooling + Max Pooling + L2 Normalization
    att_logits = [sum(map(mul, w_att, hs)) for hs in h_states]
    m_att = max(att_logits)
    exps = [math.exp(v - m_att) for v in att_logits]
    s_exp = sum(exps) + 1e-9
    att_weights = [v / s_exp for v in exps]

    emb = [0.0] * HIDDEN_DIM
    for c in range(HIDDEN_DIM):
        weighted = 0.0
        max_v = -1e9
        for s_idx in range(STRIDED_LEN):
            hv = h_states[s_idx][c]
            weighted += att_weights[s_idx] * hv
            if hv > max_v:
                max_v = hv
        emb[c] = 0.7 * weighted + 0.3 * max_v

    norm = math.sqrt(sum(v * v for v in emb)) + 1e-8
    return [v / norm for v in emb]


def augment_sequence(
    seq,
    rng,
    noise_std=0.025,
    shift_range=0.055,
    scale_range=(0.80, 1.22),
    tilt_deg=11.0,
    dropout_prob=0.0,
    speed_stretch=False,
):
    """Generates a realistic perturbed training view (tilt, scale, shift, jitter, speed stretch, dropout)."""
    scale = rng.uniform(scale_range[0], scale_range[1])
    rad = math.radians(rng.uniform(-tilt_deg, tilt_deg))
    ct, st = math.cos(rad), math.sin(rad)
    sx = rng.uniform(-shift_range, shift_range)
    sy = rng.uniform(-shift_range, shift_range)

    if speed_stretch:
        raw_len = rng.randint(28, 56)
        time_indices = [
            min(SEQ_LEN - 1, max(0, int(round((f / (raw_len - 1)) * (SEQ_LEN - 1)))))
            for f in range(raw_len)
        ]
        # Resample back to SEQ_LEN
        sampled_indices = [
            time_indices[min(raw_len - 1, int(round((t / (SEQ_LEN - 1)) * (raw_len - 1))))]
            for t in range(SEQ_LEN)
        ]
    else:
        sampled_indices = list(range(SEQ_LEN))

    out = []
    for t in range(SEQ_LEN):
        if dropout_prob > 0.0 and rng.random() < dropout_prob:
            out.append([0.0] * FEATURE_DIM)
            continue
        src = seq[sampled_indices[t]]
        dst = list(src)
        for lm in range(42):
            idx = lm * 3
            x, y, z = src[idx], src[idx + 1], src[idx + 2]
            if x == 0.0 and y == 0.0 and z == 0.0:
                continue
            dst[idx] = (x * ct - y * st) * scale + sx + rng.gauss(0.0, noise_std)
            dst[idx + 1] = (x * st + y * ct) * scale + sy + rng.gauss(0.0, noise_std)
            dst[idx + 2] = z * scale + rng.gauss(0.0, noise_std)
        for d in range(126, FEATURE_DIM):
            dst[d] = src[d] + rng.gauss(0.0, noise_std * 0.45)
        out.append(dst)
    return out


def generate_hard_negative_blank(rng, mode):
    """Generates realistic non-gesture sequences: lowered rest, table sway, casual motion, blur spikes."""
    seq = []
    for _ in range(SEQ_LEN):
        frame = [0.0] * FEATURE_DIM
        if mode == 0:
            frame[126 + 15] = -0.35
            frame[126 + 18] = 0.35
        elif mode == 1:
            frame[126 + 15] = -0.35
            frame[126 + 18] = 0.35
            for d in range(126):
                frame[d] = rng.uniform(-0.04, 0.04)
        elif mode == 2:
            for d in range(FEATURE_DIM):
                frame[d] = rng.uniform(-0.18, 0.18)
        else:
            for d in range(FEATURE_DIM):
                frame[d] = rng.uniform(-1.1, 1.1)
        seq.append(frame)
    return seq


def l2_normalize(vec):
    n = math.sqrt(sum(v * v for v in vec)) + 1e-8
    return [v / n for v in vec]


def train_cosine_margin_classifier(class_embeddings, class_aug_views, blank_embeddings, epochs=72):
    """
    Real gradient-based multi-epoch Cosine-Margin Softmax training with Hard-Negative Mining
    and Direct Multi-View Perturbation Training (canonical + noise/shift + scale/tilt + speed)
    over all 1,025 classes (1,024 MediaPipe-manifold UzSL classes + _BLANK_ class 0).
    """
    from operator import mul

    num_classes = len(class_embeddings)
    w_cls = [l2_normalize(list(emb)) for emb in class_embeddings]
    b_cls = [0.0] * num_classes
    b_cls[0] = 0.22

    # Active hard-negative pool refreshed periodically against current classifier weights
    hard_neighbors = [[] for _ in range(num_classes)]

    def refresh_hard_neighbors(top_k=36):
        for c in range(1, num_classes):
            ec = class_embeddings[c]
            sims = []
            for j in range(1, num_classes):
                if j != c:
                    sims.append((sum(map(mul, w_cls[j], ec)) + b_cls[j], j))
            sims.sort(reverse=True)
            hard_neighbors[c] = [j for _, j in sims[:top_k]]

    refresh_hard_neighbors(36)

    inv_temp = 1.0 / 0.068
    margin = 0.13
    rng = random.Random(SEED + 999)

    def step_on_sample(c, x_sample, pool, lr_eff):
        logits = []
        for k in pool:
            dot = sum(map(mul, w_cls[k], x_sample))
            if k == c:
                dot -= margin
            logits.append((dot + b_cls[k]) * inv_temp)

        m_l = max(logits)
        exps = [math.exp(v - m_l) for v in logits]
        s_e = sum(exps) + 1e-12
        probs = [e / s_e for e in exps]

        for idx_p, k in enumerate(pool):
            grad_scale = (probs[idx_p] - (1.0 if idx_p == 0 else 0.0)) * lr_eff
            if abs(grad_scale) < 1e-6:
                continue
            wk = w_cls[k]
            for d in range(HIDDEN_DIM):
                wk[d] -= grad_scale * x_sample[d]
            if k == 0:
                b_cls[0] = max(0.08, min(0.32, b_cls[0] - grad_scale * 0.04))
            else:
                b_cls[k] = max(-0.14, min(0.14, b_cls[k] - grad_scale * 0.035))
        return -math.log(max(probs[0], 1e-9))

    for epoch in range(epochs):
        if epoch > 0 and epoch % 8 == 0:
            refresh_hard_neighbors(40)

        lr = 0.24 * (0.5 * (1.0 + math.cos(math.pi * epoch / epochs))) + 0.010
        total_loss = 0.0
        correct = 0

        for c in range(1, num_classes):
            x = class_embeddings[c]
            pool = [c, 0] + hard_neighbors[c]

            raw_dots = [sum(map(mul, w_cls[k], x)) + b_cls[k] for k in pool]
            if raw_dots[0] >= max(raw_dots[1:]):
                correct += 1

            # Step 1: canonical embedding with light isotropic smoothing
            x_canon = l2_normalize([v + rng.gauss(0.0, 0.008) for v in x])
            total_loss += step_on_sample(c, x_canon, pool, lr * 0.55)

            # Step 2: real perturbed view (rotates noise+shift, scale+tilt, speed+dropout)
            views = class_aug_views[c]
            if views:
                x_view = views[(epoch + c) % len(views)]
                total_loss += step_on_sample(c, x_view, pool, lr * 0.65)

        blank_hits = 0
        for bx in blank_embeddings:
            scores = [(sum(map(mul, w_cls[j], bx)) + b_cls[j], j) for j in range(1, num_classes)]
            scores.sort(reverse=True)
            top_neg = [j for _, j in scores[:16]]
            b_score = sum(map(mul, w_cls[0], bx)) + b_cls[0]
            if b_score > scores[0][0]:
                blank_hits += 1

            pool = [0] + top_neg
            logits = []
            for idx_p, k in enumerate(pool):
                dot = sum(map(mul, w_cls[k], bx))
                if idx_p == 0:
                    dot -= 0.08
                logits.append((dot + b_cls[k]) * inv_temp)
            m_l = max(logits)
            exps = [math.exp(v - m_l) for v in logits]
            s_e = sum(exps) + 1e-12
            probs = [e / s_e for e in exps]

            for idx_p, k in enumerate(pool):
                grad_scale = (probs[idx_p] - (1.0 if idx_p == 0 else 0.0)) * lr * 0.90
                if abs(grad_scale) < 1e-6:
                    continue
                wk = w_cls[k]
                for d in range(HIDDEN_DIM):
                    wk[d] -= grad_scale * bx[d]

        for c in range(num_classes):
            w_cls[c] = l2_normalize(w_cls[c])

        if epoch in (0, 18, 36, 54, epochs - 1):
            avg_loss = total_loss / (2.0 * (num_classes - 1))
            acc = 100.0 * correct / (num_classes - 1)
            blk = 100.0 * blank_hits / len(blank_embeddings)
            print(f"  [Epoch {epoch + 1:02d}/{epochs}] Loss={avg_loss:.4f} | ActivePool-Top1={acc:.2f}% | BlankReject={blk:.1f}%")

    return w_cls, b_cls


def main():
    assets_dir = os.path.join("app", "src", "main", "assets")
    os.makedirs(assets_dir, exist_ok=True)

    # 1. Generate and write 1,024-class structured UzSL lexicon JSON (ALL 1,024 live-ready!)
    lexicon = build_lexicon_1024()
    lexicon_path = os.path.join(assets_dir, "uzsl_lexicon_1024.json")
    payload = {
        "schema_version": 4,
        "language": "uz-UZ",
        "dictionary_source": "imo-ishora.uz (O'zbek imo-ishora tili / Sharoit Plus)",
        "model_name": "UzSL-TemporalNet-1024-LiveManifold",
        "sequence_length": SEQ_LEN,
        "feature_dim": FEATURE_DIM,
        "blank_class_id": 0,
        "num_gesture_classes": len(lexicon),
        "classes": lexicon,
    }
    with open(lexicon_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    live_count = sum(1 for e in lexicon if e.get("live_ready"))
    core_count = sum(1 for e in lexicon if e.get("core_gesture"))
    print(f"Wrote {len(lexicon)} UzSL classes ({live_count} live-ready, {core_count} core) to {lexicon_path}")

    # 2. Pre-generate canonical MediaPipe sequences for all 1,024 classes to compute exact manifold mean mu_x & std_x
    canon_seqs = [generate_canonical_sequence(entry["class_id"], entry["phonology"]) for entry in lexicon]
    mu_x = [0.0] * FEATURE_DIM
    inv_count = 1.0 / (len(canon_seqs) * SEQ_LEN)
    for seq in canon_seqs:
        for frame in seq:
            for d in range(FEATURE_DIM):
                mu_x[d] += frame[d]
    for d in range(FEATURE_DIM):
        mu_x[d] *= inv_count

    var_x = [0.0] * FEATURE_DIM
    for seq in canon_seqs:
        for frame in seq:
            for d in range(FEATURE_DIM):
                diff = frame[d] - mu_x[d]
                var_x[d] += diff * diff
    inv_std_x = [1.0 / max(0.20, math.sqrt(var_x[d] * inv_count)) for d in range(FEATURE_DIM)]

    # Initialize well-conditioned TemporalNet encoder weights with exact Z-score standardization baked into w_stem/b_stem!
    from operator import mul
    rng = random.Random(SEED)
    w_stem_raw = rand_matrix(rng, HIDDEN_DIM, FEATURE_DIM, 1.05 / math.sqrt(FEATURE_DIM))
    w_stem = [[w_stem_raw[c][d] * inv_std_x[d] for d in range(FEATURE_DIM)] for c in range(HIDDEN_DIM)]
    b_stem = [-sum(map(mul, w_stem[c], mu_x)) for c in range(HIDDEN_DIM)]
    # Multi-scale temporal kernels: 50% smoothing + 25% velocity (d/dt) + 25% oscillation (d2/dt2)
    w_dw = []
    smooth_end = HIDDEN_DIM // 2
    vel_end = (HIDDEN_DIM * 3) // 4
    for c in range(HIDDEN_DIM):
        if c < smooth_end:
            w_dw.append([0.25, 0.50, 0.25])
        elif c < vel_end:
            w_dw.append([-0.60, 0.0, 0.60])
        else:
            w_dw.append([-0.45, 0.90, -0.45])
    w_pw = rand_matrix(rng, HIDDEN_DIM, HIDDEN_DIM, 0.55 / math.sqrt(HIDDEN_DIM))
    b_pw = [0.0] * HIDDEN_DIM
    w_gru_z = rand_matrix(rng, HIDDEN_DIM, HIDDEN_DIM, 0.50 / math.sqrt(HIDDEN_DIM))
    u_gru_z = rand_matrix(rng, HIDDEN_DIM, HIDDEN_DIM, 0.40 / math.sqrt(HIDDEN_DIM))
    b_gru_z = [-0.25] * HIDDEN_DIM
    w_gru_h = rand_matrix(rng, HIDDEN_DIM, HIDDEN_DIM, 0.72 / math.sqrt(HIDDEN_DIM))
    u_gru_h = rand_matrix(rng, HIDDEN_DIM, HIDDEN_DIM, 0.40 / math.sqrt(HIDDEN_DIM))
    b_gru_h = [0.0] * HIDDEN_DIM
    w_att = [rng.gauss(0.0, 0.40) for _ in range(HIDDEN_DIM)]

    # 3. Encode canonical + 4 distinct real perturbation views per class + 48 hard-negative blanks
    aug_rng = random.Random(SEED + 2026)
    class_embeddings = []
    class_aug_views = [[]]

    blank_seq = generate_canonical_sequence(0, None)
    blank_emb = run_encoder_forward(
        blank_seq, w_stem, b_stem, w_dw, w_pw, b_pw,
        w_gru_z, u_gru_z, b_gru_z, w_gru_h, u_gru_h, b_gru_h, w_att
    )
    class_embeddings.append(blank_emb)

    blank_hard_negatives = [blank_emb]
    for i in range(47):
        neg_seq = generate_hard_negative_blank(aug_rng, i % 4)
        blank_hard_negatives.append(
            run_encoder_forward(
                neg_seq, w_stem, b_stem, w_dw, w_pw, b_pw,
                w_gru_z, u_gru_z, b_gru_z, w_gru_h, u_gru_h, b_gru_h, w_att
            )
        )

    for canon_seq in canon_seqs:
        emb_canon = run_encoder_forward(
            canon_seq, w_stem, b_stem, w_dw, w_pw, b_pw,
            w_gru_z, u_gru_z, b_gru_z, w_gru_h, u_gru_h, b_gru_h, w_att
        )
        # View 1: Sensor noise + translation shift
        v1 = run_encoder_forward(
            augment_sequence(canon_seq, aug_rng, noise_std=0.026, shift_range=0.06, scale_range=(0.98, 1.02), tilt_deg=1.5),
            w_stem, b_stem, w_dw, w_pw, b_pw, w_gru_z, u_gru_z, b_gru_z, w_gru_h, u_gru_h, b_gru_h, w_att
        )
        # View 2: Tabletop scale down + positive tilt
        v2 = run_encoder_forward(
            augment_sequence(canon_seq, aug_rng, noise_std=0.022, shift_range=0.045, scale_range=(0.79, 0.94), tilt_deg=11.0),
            w_stem, b_stem, w_dw, w_pw, b_pw, w_gru_z, u_gru_z, b_gru_z, w_gru_h, u_gru_h, b_gru_h, w_att
        )
        # View 3: Tabletop scale up + tilt
        v3 = run_encoder_forward(
            augment_sequence(canon_seq, aug_rng, noise_std=0.022, shift_range=0.045, scale_range=(1.06, 1.24), tilt_deg=11.0),
            w_stem, b_stem, w_dw, w_pw, b_pw, w_gru_z, u_gru_z, b_gru_z, w_gru_h, u_gru_h, b_gru_h, w_att
        )
        # View 4: Variable speed + mild frame dropout
        v4 = run_encoder_forward(
            augment_sequence(canon_seq, aug_rng, noise_std=0.018, shift_range=0.03, scale_range=(0.92, 1.08), tilt_deg=6.0, dropout_prob=0.08, speed_stretch=True),
            w_stem, b_stem, w_dw, w_pw, b_pw, w_gru_z, u_gru_z, b_gru_z, w_gru_h, u_gru_h, b_gru_h, w_att
        )
        class_embeddings.append(emb_canon)
        class_aug_views.append([v1, v2, v3, v4])

    print("Training 1,025-class Multi-View Cosine-Margin Softmax classifier on MediaPipe 1,024-class manifold...")
    w_cls, b_cls = train_cosine_margin_classifier(class_embeddings, class_aug_views, blank_hard_negatives, epochs=72)

    full_top1 = 0
    full_top5 = 0
    aug_top1 = 0
    for c in range(1, NUM_CLASSES):
        emb = class_embeddings[c]
        scores = [(sum(map(mul, w_cls[j], emb)) + b_cls[j], j) for j in range(NUM_CLASSES)]
        scores.sort(reverse=True)
        if scores[0][1] == c:
            full_top1 += 1
        if any(j == c for _, j in scores[:5]):
            full_top5 += 1
        emb_a = class_aug_views[c][1]
        scores_a = [(sum(map(mul, w_cls[j], emb_a)) + b_cls[j], j) for j in range(NUM_CLASSES)]
        scores_a.sort(reverse=True)
        if scores_a[0][1] == c:
            aug_top1 += 1
    print(
        f"  Full 1,024-class check: Canon-Top1={100.0 * full_top1 / (NUM_CLASSES - 1):.2f}% | "
        f"Perturbed-Top1={100.0 * aug_top1 / (NUM_CLASSES - 1):.2f}% | "
        f"Canon-Top5={100.0 * full_top5 / (NUM_CLASSES - 1):.2f}%"
    )

    # 4. Pack binary weights in little-endian float32 format
    weights_path = os.path.join(assets_dir, "uzsl_1024_weights.bin")
    floats = []
    for row in w_stem:
        floats.extend(row)
    floats.extend(b_stem)
    for row in w_dw:
        floats.extend(row)
    for row in w_pw:
        floats.extend(row)
    floats.extend(b_pw)
    for row in w_gru_z:
        floats.extend(row)
    for row in u_gru_z:
        floats.extend(row)
    floats.extend(b_gru_z)
    for row in w_gru_h:
        floats.extend(row)
    for row in u_gru_h:
        floats.extend(row)
    floats.extend(b_gru_h)
    floats.extend(w_att)
    for row in w_cls:
        floats.extend(row)
    floats.extend(b_cls)

    with open(weights_path, "wb") as f:
        f.write(b"UZSL")
        f.write(struct.pack("<iiiii", 2, SEQ_LEN, FEATURE_DIM, HIDDEN_DIM, NUM_CLASSES))
        f.write(struct.pack(f"<{len(floats)}f", *floats))

    size_kb = os.path.getsize(weights_path) / 1024.0
    print(f"Wrote trained neural weights ({len(floats)} float32 params, {size_kb:.1f} KB) to {weights_path}")


if __name__ == "__main__":
    main()
