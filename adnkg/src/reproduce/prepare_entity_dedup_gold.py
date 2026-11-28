import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO_ROOT / "dataset" / ".raw" / "entities.csv"
DEFAULT_OUTPUT = REPO_ROOT / "dataset" / "entities_gold.json"

MANUAL_ALIASES = {
    # Original curated rules
    "chủ tịch hồ chí minh": (
        "hồ chí minh",
        "Honorific title and personal name identify the same person.",
    ),
    "chủ tịch nước": (
        "tôn đức thắng",
        "In the 1976 source paragraph, the title appears directly before Tôn Đức Thắng's name and refers to him.",
    ),
    "phong trào bình dân học vụ": (
        "bình dân học vụ",
        "The movement label and its short form refer to the same movement.",
    ),
    "chiến dịch chống nạn mù chữ": (
        "chiến dịch xóa nạn mù chữ",
        "Both labels refer to the 1945 anti-illiteracy campaign in these paragraphs.",
    ),
    "chiến dịch “chống nạn mù chữ”": (
        "chiến dịch xóa nạn mù chữ",
        "Both labels refer to the 1945 anti-illiteracy campaign in these paragraphs.",
    ),
    "bắc cạn": (
        "bắc kạn",
        "Historical spelling variant of the same province name.",
    ),
    "đế quốc nhật bản": (
        "nhật bản",
        "The empire/state label and short country name identify the same actor here.",
    ),
    "phát xít nhật": (
        "nhật bản",
        "In the Cao trào kháng Nhật article, this names the same Japanese wartime actor as Đế quốc Nhật Bản.",
    ),
    "phe việt minh": (
        "việt minh",
        "The faction label refers to the Viet Minh movement.",
    ),
    "cao trào kháng nhật": (
        "cao trào kháng nhật cứu nước",
        "Short and extended names of the same historical movement.",
    ),
    "khoá huấn luyện giáo viên bình dân học vụ đầu tiên": (
        "khóa huấn luyện giáo viên bình dân học vụ đầu tiên",
        "Orthographic variation in the same training-course name.",
    ),
    "kho thóc, gạo của nhật": (
        "kho thóc gạo của nhật",
        "Punctuation-only variation for the same generic object mention.",
    ),
    "thực dân pháp ở đông dương": (
        "thực dân pháp tại đông dương",
        "The source paragraphs use two locative phrasings for the same colonial actor.",
    ),
    "các lớp bình dân học vụ": (
        "các lớp học bình dân học vụ",
        "The source paragraphs use shortened and expanded labels for the literacy classes.",
    ),
    # 1. Historical figures
    "nguyễn ái quốc": (
        "hồ chí minh",
        "Aliases, birth name, revolutionary pseudonyms, and honorific titles of Hồ Chí Minh.",
    ),
    "hồ chủ tịch": (
        "hồ chí minh",
        "Aliases, birth name, revolutionary pseudonyms, and honorific titles of Hồ Chí Minh.",
    ),
    "nguyễn tất thành": (
        "hồ chí minh",
        "Aliases, birth name, revolutionary pseudonyms, and honorific titles of Hồ Chí Minh.",
    ),
    "trần lực": (
        "hồ chí minh",
        "Aliases, birth name, revolutionary pseudonyms, and honorific titles of Hồ Chí Minh.",
    ),
    "văn ba": (
        "hồ chí minh",
        "Aliases, birth name, revolutionary pseudonyms, and honorific titles of Hồ Chí Minh.",
    ),
    "bác hồ": (
        "hồ chí minh",
        "Aliases, birth name, revolutionary pseudonyms, and honorific titles of Hồ Chí Minh.",
    ),
    "nguyễn sinh cung": (
        "hồ chí minh",
        "Aliases, birth name, revolutionary pseudonyms, and honorific titles of Hồ Chí Minh.",
    ),
    "tống văn sơ": (
        "hồ chí minh",
        "Aliases, birth name, revolutionary pseudonyms, and honorific titles of Hồ Chí Minh.",
    ),
    "thầu chín": (
        "hồ chí minh",
        "Aliases, birth name, revolutionary pseudonyms, and honorific titles of Hồ Chí Minh.",
    ),
    "đại tướng võ nguyên giáp": (
        "võ nguyên giáp",
        "Military rank and shortened surname refer to General Võ Nguyên Giáp.",
    ),
    "tướng giáp": (
        "võ nguyên giáp",
        "Military rank and shortened surname refer to General Võ Nguyên Giáp.",
    ),
    "tướng de castries": (
        "christian de castries",
        "Rank titles, surname variants, spelling variant, and Vietnamese phonetic transcription of Christian de Castries.",
    ),
    "tướng đờ cát": (
        "christian de castries",
        "Rank titles, surname variants, spelling variant, and Vietnamese phonetic transcription of Christian de Castries.",
    ),
    "đại tá christian de castries": (
        "christian de castries",
        "Rank titles, surname variants, spelling variant, and Vietnamese phonetic transcription of Christian de Castries.",
    ),
    "de castries": (
        "christian de castries",
        "Rank titles, surname variants, spelling variant, and Vietnamese phonetic transcription of Christian de Castries.",
    ),
    "castries": (
        "christian de castries",
        "Rank titles, surname variants, spelling variant, and Vietnamese phonetic transcription of Christian de Castries.",
    ),
    "de castrie": (
        "christian de castries",
        "Rank titles, surname variants, spelling variant, and Vietnamese phonetic transcription of Christian de Castries.",
    ),
    "đại tá castries": (
        "christian de castries",
        "Rank titles, surname variants, spelling variant, and Vietnamese phonetic transcription of Christian de Castries.",
    ),
    "tổng chỉ huy henri navarre": (
        "henri navarre",
        "Surname and military title variants of General Henri Navarre.",
    ),
    "navarre": (
        "henri navarre",
        "Surname and military title variants of General Henri Navarre.",
    ),
    "tướng navarre": (
        "henri navarre",
        "Surname and military title variants of General Henri Navarre.",
    ),
    "radford": (
        "arthur w. radford",
        "Rank title, middle-initial, and surname variants of Admiral Arthur W. Radford.",
    ),
    "đô đốc arthur w. radford": (
        "arthur w. radford",
        "Rank title, middle-initial, and surname variants of Admiral Arthur W. Radford.",
    ),
    "đô đốc arthur radford": (
        "arthur w. radford",
        "Rank title, middle-initial, and surname variants of Admiral Arthur W. Radford.",
    ),
    "arthur radford": (
        "arthur w. radford",
        "Rank title, middle-initial, and surname variants of Admiral Arthur W. Radford.",
    ),
    "valluy": (
        "jean-étienne valluy",
        "Rank title and surname variants of General Jean-Étienne Valluy.",
    ),
    "tướng valluy": (
        "jean-étienne valluy",
        "Rank title and surname variants of General Jean-Étienne Valluy.",
    ),
    "tướng jean-etienne valluy": (
        "jean-étienne valluy",
        "Rank title and surname variants of General Jean-Étienne Valluy.",
    ),
    "tướng salan": (
        "raoul salan",
        "Rank title and surname variants of General Raoul Salan.",
    ),
    "tướng raoul salan": (
        "raoul salan",
        "Rank title and surname variants of General Raoul Salan.",
    ),
    "salan": (
        "raoul salan",
        "Rank title and surname variants of General Raoul Salan.",
    ),
    "terauchi": (
        "terauchi hisaichi",
        "Rank title and surname variants of Field Marshal Terauchi Hisaichi.",
    ),
    "thống chế terauchi": (
        "terauchi hisaichi",
        "Rank title and surname variants of Field Marshal Terauchi Hisaichi.",
    ),
    "trung tướng marcel bigeard": (
        "marcel bigeard",
        "Rank title and surname variants of Marcel Bigeard.",
    ),
    "thiếu tá bigeard": (
        "marcel bigeard",
        "Rank title and surname variants of Marcel Bigeard.",
    ),
    "bigeard": (
        "marcel bigeard",
        "Rank title and surname variants of Marcel Bigeard.",
    ),
    "tướng cogny": (
        "rené cogny",
        "Rank title and surname variant of General René Cogny.",
    ),
    "tổng thống eisenhower": (
        "dwight d. eisenhower",
        "Presidential title and surname variants of Dwight D. Eisenhower.",
    ),
    "eisenhower": (
        "dwight d. eisenhower",
        "Presidential title and surname variants of Dwight D. Eisenhower.",
    ),
    "bí thư thứ nhất lê duẩn": (
        "lê duẩn",
        "Party title and personal name refer to Lê Duẩn.",
    ),
    "tổng thống mỹ lyndon b. johnson": (
        "lyndon b. johnson",
        "Presidential title and personal name refer to Lyndon B. Johnson.",
    ),
    "vua bảo đại": (
        "bảo đại",
        "Royal title and citizen name of Emperor Bảo Đại.",
    ),
    "công dân vĩnh thụy": (
        "bảo đại",
        "Royal title and citizen name of Emperor Bảo Đại.",
    ),
    "hàm nghi": (
        "vua hàm nghi",
        "Royal title, reign name, and personal name (Ưng Lịch) of Emperor Hàm Nghi.",
    ),
    "ưng lịch": (
        "vua hàm nghi",
        "Royal title, reign name, and personal name (Ưng Lịch) of Emperor Hàm Nghi.",
    ),
    "trung tá pierre langlais": (
        "pierre langlais",
        "Military rank and surname variants of Pierre Langlais.",
    ),
    "langlais": (
        "pierre langlais",
        "Military rank and surname variants of Pierre Langlais.",
    ),
    "đại tá pierre langlais": (
        "pierre langlais",
        "Military rank and surname variants of Pierre Langlais.",
    ),
    "tướng paul ély": (
        "paul ély",
        "Military title and role-qualified surname refer to General Paul Ély.",
    ),
    "tổng tham mưu trưởng pháp - ely": (
        "paul ély",
        "Military title and role-qualified surname refer to General Paul Ély.",
    ),
    "đại đội trưởng tạ quốc luật": (
        "tạ quốc luật",
        "Military rank and personal name refer to Tạ Quốc Luật.",
    ),
    "đại tá charles piroth": (
        "charles piroth",
        "Military rank variants of Charles Piroth.",
    ),
    "trung tá charles piroth": (
        "charles piroth",
        "Military rank variants of Charles Piroth.",
    ),
    "chủ tịch nước tôn đức thắng": (
        "tôn đức thắng",
        "Presidential title and personal name refer to Tôn Đức Thắng.",
    ),
    "đại úy jean pouget": (
        "jean pouget",
        "Military rank and personal name refer to Jean Pouget.",
    ),
    "trung tá jules gaucher": (
        "jules gaucher",
        "Military rank and personal name refer to Jules Gaucher.",
    ),
    # 2. Organizations, parties, countries & armed forces
    "qđnd việt nam": (
        "quân đội nhân dân việt nam",
        "Abbreviations and shortened army labels referring to the Vietnam People's Army.",
    ),
    "bộ đội việt nam": (
        "quân đội nhân dân việt nam",
        "Abbreviations and shortened army labels referring to the Vietnam People's Army.",
    ),
    "quân đội việt nam": (
        "quân đội nhân dân việt nam",
        "Abbreviations and shortened army labels referring to the Vietnam People's Army.",
    ),
    "quân việt nam": (
        "quân đội nhân dân việt nam",
        "Abbreviations and shortened army labels referring to the Vietnam People's Army.",
    ),
    "qđndvn": (
        "quân đội nhân dân việt nam",
        "Abbreviations and shortened army labels referring to the Vietnam People's Army.",
    ),
    "phong trào độc lập việt minh": (
        "việt minh",
        "Full name and movement/front labels referring to the Việt Minh.",
    ),
    "mặt trận việt minh": (
        "việt minh",
        "Full name and movement/front labels referring to the Việt Minh.",
    ),
    "phong trào việt minh": (
        "việt minh",
        "Full name and movement/front labels referring to the Việt Minh.",
    ),
    "việt nam độc lập đồng minh": (
        "việt minh",
        "Full name and movement/front labels referring to the Việt Minh.",
    ),
    "mỹ": (
        "hoa kỳ",
        "Formal and common Vietnamese country names for the United States.",
    ),
    "nhật": (
        "nhật bản",
        "Shortened country name for Japan.",
    ),
    "đảng cộng sản đông dương": (
        "đảng cộng sản việt nam",
        "Historical names across periods of the Communist Party of Vietnam.",
    ),
    "đảng lao động việt nam": (
        "đảng cộng sản việt nam",
        "Historical names across periods of the Communist Party of Vietnam.",
    ),
    "trung ương đảng lao động việt nam": (
        "trung ương đảng",
        "Shortened and period-specific labels for the Party Central Committee.",
    ),
    "quốc dân đảng": (
        "việt nam quốc dân đảng",
        "Shortened party name referring to Việt Nam Quốc dân Đảng (distinct from Trung Hoa Quốc dân Đảng).",
    ),
    "đại việt": (
        "đại việt quốc dân đảng",
        "Shortened party name referring to Đại Việt Quốc dân Đảng.",
    ),
    "đệ tam quốc tế": (
        "quốc tế cộng sản",
        "Alternate historical name (Third International) for the Comintern.",
    ),
    "đoàn thanh niên tiền phong": (
        "thanh niên tiền phong",
        "Movement and organization prefixes for Thanh niên Tiền phong.",
    ),
    "phong trào thanh niên tiền phong": (
        "thanh niên tiền phong",
        "Movement and organization prefixes for Thanh niên Tiền phong.",
    ),
    "bộ tổng tham mưu": (
        "bộ tổng tham mưu quân đội nhân dân việt nam",
        "Shortened name of the General Staff of the Vietnam People's Army.",
    ),
    "bộ tổng tư lệnh quân đội quốc gia việt nam": (
        "bộ tổng chỉ huy",
        "Alternate high-command naming for the Vietnamese supreme military command.",
    ),
    "ban thường vụ trung ương đảng cộng sản việt nam": (
        "thường vụ trung ương đảng",
        "Full and period-specific names of the Party Central Committee Standing Committee.",
    ),
    "thường vụ trung ương đảng cộng sản đông dương": (
        "thường vụ trung ương đảng",
        "Full and period-specific names of the Party Central Committee Standing Committee.",
    ),
    # 3. Locations, strongpoints, events & documents
    "a1": (
        "cứ điểm a1",
        "Vietnamese and French codenames (A1 / Eliane 2) for the same Dien Bien Phu strongpoint.",
    ),
    "cao điểm a1": (
        "cứ điểm a1",
        "Vietnamese and French codenames (A1 / Eliane 2) for the same Dien Bien Phu strongpoint.",
    ),
    "eliane a1": (
        "cứ điểm a1",
        "Vietnamese and French codenames (A1 / Eliane 2) for the same Dien Bien Phu strongpoint.",
    ),
    "đồi a1": (
        "cứ điểm a1",
        "Vietnamese and French codenames (A1 / Eliane 2) for the same Dien Bien Phu strongpoint.",
    ),
    "eliane 2": (
        "cứ điểm a1",
        "Vietnamese and French codenames (A1 / Eliane 2) for the same Dien Bien Phu strongpoint.",
    ),
    "eliane 1": (
        "cứ điểm c1",
        "Vietnamese and French codenames (C1 / Eliane 1) for the same Dien Bien Phu strongpoint.",
    ),
    "c1": (
        "cứ điểm c1",
        "Vietnamese and French codenames (C1 / Eliane 1) for the same Dien Bien Phu strongpoint.",
    ),
    "cao điểm c1": (
        "cứ điểm c1",
        "Vietnamese and French codenames (C1 / Eliane 1) for the same Dien Bien Phu strongpoint.",
    ),
    "eliane 4": (
        "cứ điểm c2",
        "Vietnamese and French codenames (C2 / Eliane 4) for the same Dien Bien Phu strongpoint.",
    ),
    "c2": (
        "cứ điểm c2",
        "Vietnamese and French codenames (C2 / Eliane 4) for the same Dien Bien Phu strongpoint.",
    ),
    "cao điểm c2": (
        "cứ điểm c2",
        "Vietnamese and French codenames (C2 / Eliane 4) for the same Dien Bien Phu strongpoint.",
    ),
    "đồi d1": (
        "cứ điểm d1",
        "Vietnamese and French codenames (D1 / Dominique 2) for the same Dien Bien Phu strongpoint.",
    ),
    "dominique 2": (
        "cứ điểm d1",
        "Vietnamese and French codenames (D1 / Dominique 2) for the same Dien Bien Phu strongpoint.",
    ),
    "d1": (
        "cứ điểm d1",
        "Vietnamese and French codenames (D1 / Dominique 2) for the same Dien Bien Phu strongpoint.",
    ),
    "cao điểm d1": (
        "cứ điểm d1",
        "Vietnamese and French codenames (D1 / Dominique 2) for the same Dien Bien Phu strongpoint.",
    ),
    "e": (
        "cứ điểm e",
        "Short and terrain-qualified labels for Dien Bien Phu strongpoint E.",
    ),
    "cao điểm e": (
        "cứ điểm e",
        "Short and terrain-qualified labels for Dien Bien Phu strongpoint E.",
    ),
    "cứ điểm béatrice": (
        "him lam",
        "Vietnamese and French names (Him Lam / Béatrice) for the same strongpoint.",
    ),
    "trung tâm đề kháng him lam": (
        "him lam",
        "Vietnamese and French names (Him Lam / Béatrice) for the same strongpoint.",
    ),
    "cứ điểm beatrice": (
        "him lam",
        "Vietnamese and French names (Him Lam / Béatrice) for the same strongpoint.",
    ),
    "cứ điểm 505a (dominique 3)": (
        "cứ điểm 505a",
        "Vietnamese and French codenames (505A / Dominique 3) for the same Dien Bien Phu strongpoint.",
    ),
    "quảng trường puginier": (
        "quảng trường ba đình",
        "Colonial-era name (Quảng trường Puginier) and modern name of Ba Đình Square.",
    ),
    "sài gòn": (
        "thành phố hồ chí minh",
        "Historical and modern names of Ho Chi Minh City / Saigon.",
    ),
    "thành phố sài gòn": (
        "thành phố hồ chí minh",
        "Historical and modern names of Ho Chi Minh City / Saigon.",
    ),
    "thành phố sài gòn – gia định": (
        "thành phố hồ chí minh",
        "Historical and modern names of Ho Chi Minh City / Saigon.",
    ),
    "tập đoàn cứ điểm điện biên phủ": (
        "điện biên phủ",
        "Place name, fortified complex label, and basin label for Điện Biên Phủ.",
    ),
    "lòng chảo điện biên": (
        "điện biên phủ",
        "Place name, fortified complex label, and basin label for Điện Biên Phủ.",
    ),
    "mang cá": (
        "đồn mang cá",
        "Fort/base and short labels for Mang Cá garrison.",
    ),
    "căn cứ mang cá": (
        "đồn mang cá",
        "Fort/base and short labels for Mang Cá garrison.",
    ),
    "kế hoạch nava": (
        "kế hoạch navarre",
        "French spelling and Vietnamese phonetic spelling of the Navarre Plan.",
    ),
    "bản tuyên ngôn độc lập việt nam": (
        "tuyên ngôn độc lập việt nam",
        "Shortened and full document titles for Vietnam's Declaration of Independence.",
    ),
    "tuyên ngôn độc lập": (
        "tuyên ngôn độc lập việt nam",
        "Shortened and full document titles for Vietnam's Declaration of Independence.",
    ),
    "tuyên ngôn nhân quyền và dân quyền pháp năm 1791": (
        "tuyên ngôn nhân quyền và dân quyền của pháp",
        "Dated and undated titles for the French Declaration of the Rights of Man and of the Citizen.",
    ),
    "tuyên ngôn độc lập của hoa kỳ": (
        "tuyên ngôn độc lập hoa kỳ",
        "Minor phrasing variants for the United States Declaration of Independence.",
    ),
    "hội nghị genève về vấn đề đông dương": (
        "hội nghị genève",
        "Short and topic-qualified names of the Geneva Conference.",
    ),
    "hội nghị hòa bình versailles": (
        "hội nghị versailles",
        "Short and full names of the Versailles Peace Conference.",
    ),
    "cao trào kháng nhật cứu nước-khởi nghĩa từng phần": (
        "cao trào kháng nhật cứu nước",
        "Short and extended punctuation variants of the same anti-Japanese movement.",
    ),
    "cao trào kháng nhật cứu nước/khởi nghĩa từng phần": (
        "cao trào kháng nhật cứu nước",
        "Short and extended punctuation variants of the same anti-Japanese movement.",
    ),
    "xô-viết nghệ tĩnh": (
        "xô viết nghệ tĩnh",
        "Movement prefix and hyphenation variants of Nghệ-Tĩnh Soviets.",
    ),
    "phong trào xô viết nghệ tĩnh": (
        "xô viết nghệ tĩnh",
        "Movement prefix and hyphenation variants of Nghệ-Tĩnh Soviets.",
    ),
    "nhật/pháp bắn nhau và hành động của chúng ta": (
        "chỉ thị “nhật - pháp bắn nhau và hành động của chúng ta”",
        "Shortened and full title variants of the March 12, 1945 directive.",
    ),
    "bài thơ “toàn thắng ắt về ta”": (
        "bài thơ chúc tết “toàn thắng ắt về ta”",
        "Shortened and full title variants of Hồ Chí Minh's 1968 New Year poem.",
    ),
    "đập tan tư tưởng hữu khuynh": (
        "bài “đập tan tư tưởng hữu khuynh”",
        "Article title and prefixed article label refer to the same 1957 Nhân Dân article.",
    ),
    "“cuộc hành binh chim kền kền” (opération vautour)": (
        "cuộc hành binh chim kền kền",
        "Bilingual parenthesized title and Vietnamese title refer to Operation Vulture.",
    ),
}

PREFERRED_NAMES = {
    "hồ chí minh": "Hồ Chí Minh",
    "võ nguyên giáp": "Võ Nguyên Giáp",
    "christian de castries": "Christian de Castries",
    "henri navarre": "Henri Navarre",
    "arthur w. radford": "Arthur W. Radford",
    "jean-étienne valluy": "Jean-Étienne Valluy",
    "raoul salan": "Raoul Salan",
    "terauchi hisaichi": "Terauchi Hisaichi",
    "marcel bigeard": "Marcel Bigeard",
    "rené cogny": "René Cogny",
    "dwight d. eisenhower": "Dwight D. Eisenhower",
    "lê duẩn": "Lê Duẩn",
    "lyndon b. johnson": "Lyndon B. Johnson",
    "bảo đại": "Bảo Đại",
    "vua hàm nghi": "Vua Hàm Nghi",
    "pierre langlais": "Pierre Langlais",
    "paul ély": "Paul Ély",
    "tạ quốc luật": "Tạ Quốc Luật",
    "charles piroth": "Charles Piroth",
    "tôn đức thắng": "Tôn Đức Thắng",
    "jean pouget": "Jean Pouget",
    "jules gaucher": "Jules Gaucher",
    "quân đội nhân dân việt nam": "Quân đội Nhân dân Việt Nam",
    "việt minh": "Việt Minh",
    "hoa kỳ": "Hoa Kỳ",
    "nhật bản": "Nhật Bản",
    "đảng cộng sản việt nam": "Đảng Cộng sản Việt Nam",
    "trung ương đảng": "Trung ương Đảng",
    "việt nam quốc dân đảng": "Việt Nam Quốc dân Đảng",
    "đại việt quốc dân đảng": "Đại Việt Quốc dân Đảng",
    "quốc tế cộng sản": "Quốc tế Cộng sản",
    "thanh niên tiền phong": "Thanh niên Tiền phong",
    "bộ tổng tham mưu quân đội nhân dân việt nam": "Bộ Tổng Tham mưu Quân đội Nhân dân Việt Nam",
    "bộ tổng chỉ huy": "Bộ Tổng chỉ huy",
    "thường vụ trung ương đảng": "Thường vụ Trung ương Đảng",
    "cứ điểm a1": "Cứ điểm A1",
    "cứ điểm c1": "Cứ điểm C1",
    "cứ điểm c2": "Cứ điểm C2",
    "cứ điểm d1": "Cứ điểm D1",
    "cứ điểm e": "Cứ điểm E",
    "him lam": "Him Lam",
    "cứ điểm 505a": "Cứ điểm 505A",
    "quảng trường ba đình": "Quảng trường Ba Đình",
    "thành phố hồ chí minh": "Thành phố Hồ Chí Minh",
    "điện biên phủ": "Điện Biên Phủ",
    "đồn mang cá": "Đồn Mang Cá",
    "kế hoạch navarre": "Kế hoạch Navarre",
    "tuyên ngôn độc lập việt nam": "Tuyên ngôn Độc lập Việt Nam",
    "tuyên ngôn nhân quyền và dân quyền của pháp": "Tuyên ngôn Nhân quyền và Dân quyền của Pháp",
    "tuyên ngôn độc lập hoa kỳ": "Tuyên ngôn Độc lập Hoa Kỳ",
    "hội nghị genève": "Hội nghị Genève",
    "hội nghị versailles": "Hội nghị Versailles",
    "bình dân học vụ": "Bình dân học vụ",
    "chiến dịch xóa nạn mù chữ": "Chiến dịch xóa nạn mù chữ",
    "bắc kạn": "Bắc Kạn",
    "cao trào kháng nhật cứu nước": "Cao trào kháng Nhật cứu nước",
    "xô viết nghệ tĩnh": "Xô Viết Nghệ Tĩnh",
    "khóa huấn luyện giáo viên bình dân học vụ đầu tiên": (
        "Khóa huấn luyện giáo viên Bình dân học vụ đầu tiên"
    ),
    "kho thóc gạo của nhật": "Kho thóc gạo của Nhật",
    "thực dân pháp tại đông dương": "Thực dân Pháp tại Đông Dương",
    "các lớp học bình dân học vụ": "Các lớp học Bình dân học vụ",
    "chỉ thị “nhật - pháp bắn nhau và hành động của chúng ta”": (
        "Chỉ thị “Nhật - Pháp bắn nhau và hành động của chúng ta”"
    ),
    "bài thơ chúc tết “toàn thắng ắt về ta”": (
        "Bài thơ chúc Tết “Toàn thắng ắt về ta”"
    ),
    "bài “đập tan tư tưởng hữu khuynh”": "Bài “Đập tan tư tưởng hữu khuynh”",
    "cuộc hành binh chim kền kền": "Cuộc hành binh Chim kền kền",
}

TIME_VALUE = re.compile(
    r"^(?:\?|(?:\d{1,2}/){0,2}\d{4}|(?:đầu|giữa|cuối)\s+thế\s+kỷ\s+[IVX]+)$",
    re.IGNORECASE,
)
DECIMAL_COMMA_PLACEHOLDER = "\u0000"
QUOTE_PAIRS = {
    '"': '"',
    "'": "'",
    "“": "”",
    "‘": "’",
}


def strip_matching_outer_quotes(value: str) -> str:
    value = value.strip()
    while len(value) >= 2 and QUOTE_PAIRS.get(value[0]) == value[-1]:
        value = value[1:-1].strip()
    return value


def iter_parenthesized_tuples(consensus: str) -> list[str]:
    """Extract balanced top-level (...) spans so nested parentheses stay intact."""
    tuples: list[str] = []
    depth = 0
    start = -1
    for idx, ch in enumerate(consensus):
        if ch == "(":
            if depth == 0:
                start = idx + 1
            depth += 1
        elif ch == ")":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    tuples.append(consensus[start:idx])
                    start = -1
    return tuples


def parse_tuple_fields(raw_tuple: str) -> list[str]:
    protected = re.sub(r"(?<=\d),(?=\d)", DECIMAL_COMMA_PLACEHOLDER, raw_tuple)
    fields = next(csv.reader([protected], skipinitialspace=True))
    return [field.replace(DECIMAL_COMMA_PLACEHOLDER, ",").strip() for field in fields]


def normalize_name(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    value = strip_matching_outer_quotes(value)
    return " ".join(value.split())


def article_id_from_url(value: str, fallback: str) -> str:
    slug = unquote(urlsplit(value).path.rsplit("/", 1)[-1], errors="replace")
    slug = unicodedata.normalize("NFKD", slug)
    slug = "".join(char for char in slug if not unicodedata.combining(char))
    slug = re.sub(r"[^a-zA-Z0-9]", "", slug).casefold()
    if slug.startswith("binhdanhocv"):
        return "binh_dan_hoc_vu"
    if slug.startswith("caotraokhangnhatcuunu"):
        return "cao_trao_khang_nhat_cuu_nuoc"
    return slug or fallback


def clean_name(value: str) -> str:
    value = strip_matching_outer_quotes(value)
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"(?<=\d),(?=\d)", DECIMAL_COMMA_PLACEHOLDER, value)
    value = re.sub(r"\s+,", ",", value)
    value = re.sub(r",\s*", ", ", value)
    value = value.replace(DECIMAL_COMMA_PLACEHOLDER, ",")
    value = value.strip(" ,")
    if value == "súng của Nhật ở, Ngọc Hà":
        return "súng của Nhật ở Ngọc Hà"
    return value


def deduplicate_aliases(names: set[str], canonical_name: str) -> list[str]:
    """Keep one deterministic display form for each case-insensitive alias."""
    canonical_key = normalize_name(canonical_name)
    aliases_by_key: dict[str, str] = {}
    for name in sorted(
        names, key=lambda value: (normalize_name(value), value.casefold(), value)
    ):
        alias_key = normalize_name(name)
        if alias_key and alias_key != canonical_key:
            aliases_by_key.setdefault(alias_key, name)
    return sorted(aliases_by_key.values(), key=lambda value: (value.casefold(), value))


def extract_tuple_mentions(consensus: str) -> list[tuple[str, str]]:
    mentions: list[tuple[str, str]] = []
    for raw_tuple in iter_parenthesized_tuples(consensus):
        fields = parse_tuple_fields(raw_tuple)
        if not fields or len(fields) == 1:
            continue

        end = len(fields)
        removed_time_fields = 0
        while (
            end > 3
            and removed_time_fields < 3
            and TIME_VALUE.fullmatch(fields[end - 1].strip())
        ):
            end -= 1
            removed_time_fields += 1
        content = fields[:end]
        if len(content) < 3:
            continue

        relation_index = 1
        if len(content) >= 6 and normalize_name(content[4]) == "phá kho thóc":
            relation_index = 4
        subject = clean_name(", ".join(content[:relation_index]))
        object_name = clean_name(", ".join(content[relation_index + 1 :]))
        if subject:
            mentions.append((subject, "subject"))
        if object_name:
            mentions.append((object_name, "object"))
    return mentions


def build_inventory(source_path: Path) -> dict:
    with source_path.open(encoding="utf-8-sig", newline="") as source_file:
        rows = list(csv.DictReader(source_file))

    entity_mentions: dict[str, list[dict]] = defaultdict(list)
    entity_names: dict[str, set[str]] = defaultdict(set)
    tuple_count = 0
    incomplete_annotation_count = 0
    paragraph_count = 0
    article_ids = set()

    alias_rules = {
        normalize_name(alias): (normalize_name(canonical), rationale)
        for alias, (canonical, rationale) in MANUAL_ALIASES.items()
    }
    for alias_key, (canonical_key, _) in alias_rules.items():
        if alias_key == canonical_key:
            raise ValueError(f"Self-mapping in MANUAL_ALIASES: {alias_key}")
        if canonical_key in alias_rules:
            raise ValueError(
                f"Chained canonical in MANUAL_ALIASES: {alias_key} -> {canonical_key}"
            )

    for row_number, row in enumerate(rows, start=2):
        paragraph = (row.get("Paragraph") or "").strip()
        if not paragraph:
            continue
        paragraph_count += 1
        article_ids.add(
            article_id_from_url(row.get("ref_url") or "", f"row_{row_number}")
        )
        consensus = row.get("Consensus") or ""
        tuples = iter_parenthesized_tuples(consensus)
        for raw_tuple in tuples:
            fields = parse_tuple_fields(raw_tuple)
            if len(fields) >= 3:
                tuple_count += 1
            else:
                incomplete_annotation_count += 1

        for mention, role in extract_tuple_mentions(consensus):
            mention_key = normalize_name(mention)
            canonical_key = alias_rules.get(mention_key, (mention_key, ""))[0]
            canonical_name = PREFERRED_NAMES.get(canonical_key, mention)
            entity_names[canonical_key].add(canonical_name)
            entity_names[canonical_key].add(mention)
            entity_mentions[canonical_key].append(
                {
                    "surface": mention,
                    "source_row": row_number,
                    "article_id": article_id_from_url(
                        row.get("ref_url") or "", f"row_{row_number}"
                    ),
                    "source_url": (row.get("ref_url") or "").strip(),
                    "role": role,
                }
            )

    entities = []
    mention_index = 1
    for index, canonical_key in enumerate(sorted(entity_names), start=1):
        observed_names = entity_names[canonical_key]
        canonical_name = PREFERRED_NAMES.get(
            canonical_key,
            min(observed_names, key=lambda value: (value.casefold(), value)),
        )
        aliases = deduplicate_aliases(observed_names, canonical_name)
        mentions = []
        for item in entity_mentions[canonical_key]:
            mentions.append(
                {
                    "id": f"MENTION-{mention_index:04d}",
                    **item,
                }
            )
            mention_index += 1
        entities.append(
            {
                "id": f"ENT-{index:04d}",
                "name": canonical_name,
                "alias": aliases,
                "mention_count": len(mentions),
                "source_rows": sorted(
                    {item["source_row"] for item in entity_mentions[canonical_key]}
                ),
                "article_ids": sorted(
                    {
                        item["article_id"]
                        for item in entity_mentions[canonical_key]
                    }
                ),
                "mentions": mentions,
            }
        )

    manual_merges = [
        {
            "alias": alias,
            "canonical": canonical,
            "rationale": rationale,
        }
        for alias, (canonical, rationale) in MANUAL_ALIASES.items()
    ]
    return {
        "schema_version": 1,
        "source_file": source_path.name,
        "article_count": len(article_ids),
        "article_ids": sorted(article_ids),
        "paragraph_count": paragraph_count,
        "gold_tuple_count": tuple_count,
        "incomplete_annotation_entry_count": incomplete_annotation_count,
        "entity_count": len(entities),
        "manual_merges": manual_merges,
        "entities": entities,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the unique gold-entity inventory from consensus tuples."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    inventory = build_inventory(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {inventory['entity_count']} unique entities from "
        f"{inventory['gold_tuple_count']} gold tuples and "
        f"{inventory['paragraph_count']} paragraphs to {args.output}"
    )


if __name__ == "__main__":
    main()
