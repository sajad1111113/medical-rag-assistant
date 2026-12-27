"""Medical Terminology Dictionary for bilingual Persian <-> English concept mapping."""

from app.services.ingestion import normalize_medical_text


TERMINOLOGY_DICTIONARY: list[dict[str, str | list[str]]] = [
    {"english": "myocardial infarction", "persian": "سکته قلبی", "category": "cardiology", "aliases": ["mi", "stemi", "nstemi", "انفارکتوس میوکارد", "حمله قلبی", "کد 247"]},
    {"english": "acute coronary syndrome", "persian": "سندرم حاد کرونری", "category": "cardiology", "aliases": ["acs", "unstable angina", "آنژین ناپایدار", "درد پشت جناغ"]},
    {"english": "chest pain", "persian": "درد قفسه سینه", "category": "cardiology", "aliases": ["angina", "آنژین", "درد سینه", "درد قفسه"]},
    {"english": "heart failure", "persian": "نارسایی قلبی", "category": "cardiology", "aliases": ["chf", "hf", "نارسایی قلب", "ادم ریه"]},
    {"english": "hypertension", "persian": "فشار خون بالا", "category": "cardiology", "aliases": ["htn", "blood pressure", "پرفشاری خون", "فشار خون", "ایراپن"]},
    {"english": "hypotension", "persian": "افت فشار خون", "category": "cardiology", "aliases": ["shock", "شوک", "فشار پایین", "فشار افتاده"]},
    {"english": "palpitations", "persian": "تپش قلب", "category": "cardiology", "aliases": ["arrhythmia", "atrial fibrillation", "آریتمی", "ضربان نامنظم"]},
    {"english": "syncope", "persian": "غش و سنکوپ", "category": "cardiology", "aliases": ["fainting", "loss of consciousness", "سنکوپ", "بیهوشی", "سیاهی رفتن چشم"]},
    {"english": "dyspnea", "persian": "تنگی نفس", "category": "internal_medicine", "aliases": ["shortness of breath", "orthopnea", "نفس تنگی", "دشواری تنفس"]},
    {"english": "asthma", "persian": "آسم", "category": "internal_medicine", "aliases": ["bronchospasm", "wheezing", "خس خس سینه", "تنگی نفس خس خس"]},
    {"english": "pneumonia", "persian": "پنومونی", "category": "internal_medicine", "aliases": ["سینه پهلو", "عفونت ریه", "تب و سرفه خلط دار", "سرفه خلط دار"]},
    {"english": "pulmonary embolism", "persian": "آمبولی ریه", "category": "cardiology", "aliases": ["pe", "pleuritic chest pain", "درد پلورتیک", "لخته ریه"]},
    {"english": "deep vein thrombosis", "persian": "ترومبوز ورید عمقی", "category": "internal_medicine", "aliases": ["dvt", "تورم ساق پا", "ورم یک طرفه پا", "لخته پا"]},
    {"english": "aortic dissection", "persian": "دیسکسیون آئورت", "category": "cardiology", "aliases": ["درد پاره شونده", "درد بین دو کتف", "tearing chest pain"]},
    {"english": "stroke", "persian": "سکته مغزی", "category": "internal_medicine", "aliases": ["cerebrovascular accident", "tia", "کد 724", "فلج ناگهانی", "اختلال تکلم", "ضعف یک طرفه"]},
    {"english": "headache", "persian": "سردرد", "category": "internal_medicine", "aliases": ["migraine", "subarachnoid hemorrhage", "میگرن", "سردرد شدید ناگهانی"]},
    {"english": "meningitis", "persian": "مننژیت", "category": "internal_medicine", "aliases": ["nuchal rigidity", "سفتی گردن", "تب و سفتی گردن"]},
    {"english": "seizure", "persian": "تشنج", "category": "internal_medicine", "aliases": ["epilepsy", "convulsion", "صرع"]},
    {"english": "fever", "persian": "تب", "category": "internal_medicine", "aliases": ["pyrexia", "sepsis", "chills", "لرز", "تب و لرز", "سپسیس"]},
    {"english": "diabetes mellitus", "persian": "دیابت", "category": "internal_medicine", "aliases": ["dm", "hyperglycemia", "dka", "قند خون", "کتواسیدوز", "انسولین"]},
    {"english": "hypoglycemia", "persian": "افت قند خون", "category": "internal_medicine", "aliases": ["قند پایین", "هیپوگلیسمی"]},
    {"english": "appendicitis", "persian": "آپاندیسیت", "category": "surgery", "aliases": ["rlq pain", "درد شکم", "درد راست پایین شکم", "نقطه مک بورنی"]},
    {"english": "acute pancreatitis", "persian": "پانکراتیت حاد", "category": "internal_medicine", "aliases": ["pancreatitis", "epigastric pain", "درد سردل", "درد اپی گاستر", "درد منتشرشونده به پشت"]},
    {"english": "acute cholecystitis", "persian": "کله سیستیت حاد", "category": "surgery", "aliases": ["biliary colic", "gallstone", "cholangitis", "سنگ کیسه صفرا", "سنگ صفرا", "کلانژیت", "درد راست بالا"]},
    {"english": "peptic ulcer", "persian": "زخم پپتیک", "category": "internal_medicine", "aliases": ["gastritis", "gerd", "گاستریت", "سوزش سردل", "ریفلاکس", "زخم معده"]},
    {"english": "gastrointestinal bleeding", "persian": "خونریزی گوارشی", "category": "internal_medicine", "aliases": ["melena", "hematemesis", "استفراغ خونی", "مدفوع سیاه", "ملنا"]},
    {"english": "jaundice", "persian": "زردی", "category": "internal_medicine", "aliases": ["hyperbilirubinemia", "hepatitis", "یرقان", "زردی چشم", "هپاتیت"]},
    {"english": "nausea vomiting", "persian": "تهوع و استفراغ", "category": "internal_medicine", "aliases": ["vomiting", "emesis", "تهوع", "استفراغ"]},
    {"english": "diarrhea", "persian": "اسهال", "category": "internal_medicine", "aliases": ["gastroenteritis", "dehydration", "گاستروانتریت", "اسهال آبکی", "اسهال خونی"]},
    {"english": "bowel obstruction", "persian": "انسداد روده", "category": "surgery", "aliases": ["ileus", "اتساع شکم", "عدم دفع گاز"]},
    {"english": "diverticulitis", "persian": "دیورتیکولیت", "category": "surgery", "aliases": ["llq pain", "درد چپ پایین شکم"]},
    {"english": "nephrolithiasis", "persian": "سنگ کلیه", "category": "internal_medicine", "aliases": ["renal colic", "flank pain", "کولیک کلیوی", "درد پهلو", "پیلونفریت", "pyelonephritis"]},
    {"english": "urinary tract infection", "persian": "عفونت ادراری", "category": "internal_medicine", "aliases": ["uti", "cystitis", "dysuria", "سوزش ادرار", "تکرر ادرار", "سیستیت"]},
    {"english": "hematuria", "persian": "خون در ادرار", "category": "internal_medicine", "aliases": ["هماچوری", "ادرار خونی"]},
    {"english": "low back pain", "persian": "کمردرد", "category": "internal_medicine", "aliases": ["sciatica", "cauda equina", "درد کمر", "سیاتیک", "درد تیرکشنده پا"]},
    {"english": "ectopic pregnancy", "persian": "حاملگی خارج رحمی", "category": "surgery", "aliases": ["preeclampsia", "پره اکلامپسی", "خونریزی بارداری", "بارداری"]},
    {"english": "anaphylaxis", "persian": "آنافیلاکسی", "category": "guideline", "aliases": ["allergic reaction", "angioedema", "شوک آنافیلاکتیک", "حساسیت شدید", "کهیر و تنگی نفس"]},
    {"english": "tuberculosis", "persian": "سل", "category": "internal_medicine", "aliases": ["tb", "hemoptysis", "خلط خونی", "سرفه مزمن", "تعریق شبانه"]},
    {"english": "anemia", "persian": "کم خونی", "category": "internal_medicine", "aliases": ["آنمی", "رنگ پریدگی", "ضعف و بی حالی"]},
    {"english": "thyroid", "persian": "تیروئید", "category": "internal_medicine", "aliases": ["hyperthyroidism", "hypothyroidism", "کم کاری تیروئید", "پرکاری تیروئید"]},
    {"english": "sepsis", "persian": "سپسیس", "category": "guideline", "aliases": ["septic shock", "عفونت خون", "شوک سپتیک"]},
]


def expand_with_terminology(query: str) -> list[str]:
    """Expand a medical query using the curated bilingual terminology dictionary."""
    norm = normalize_medical_text(query).lower()
    terms = [query]
    for entry in TERMINOLOGY_DICTIONARY:
        en = str(entry["english"])
        fa = str(entry["persian"])
        aliases = [str(a) for a in entry["aliases"]]
        candidates = [en, fa, *aliases]
        if any(c.lower() in norm for c in candidates):
            terms.extend([en, fa, *aliases])
    return list(dict.fromkeys(terms))
