"""Text normalisation shared by training and inference (phase 2b, before L1/L2/intent).

ASR returns Hindi/Punjabi in Devanagari/Gurmukhi and English/Hinglish in Roman. Everything downstream
works on ONE script (lossy Roman), so a Hindi call and a Hinglish call share vocabulary."""
import re

# --- lossy Indic -> Roman (good enough for matching, not for display) ---
_V = {  # independent vowels
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऋ": "ri",
    "ਅ": "a", "ਆ": "a", "ਇ": "i", "ਈ": "i", "ਉ": "u", "ਊ": "u", "ਏ": "e", "ਐ": "ai", "ਓ": "o", "ਔ": "au", "ੳ": "", "ੲ": "",
}
_C = {  # consonants (carry an inherent 'a')
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ट": "t", "ठ": "th", "ड": "d",
    "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p", "फ": "f", "ब": "b", "भ": "bh",
    "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h", "ङ": "n", "ञ": "n",
    "ਕ": "k", "ਖ": "kh", "ਗ": "g", "ਘ": "gh", "ਚ": "ch", "ਛ": "chh", "ਜ": "j", "ਝ": "jh", "ਟ": "t", "ਠ": "th", "ਡ": "d",
    "ਢ": "dh", "ਣ": "n", "ਤ": "t", "ਥ": "th", "ਦ": "d", "ਧ": "dh", "ਨ": "n", "ਪ": "p", "ਫ": "f", "ਬ": "b", "ਭ": "bh",
    "ਮ": "m", "ਯ": "y", "ਰ": "r", "ਲ": "l", "ਵ": "v", "ਸ": "s", "ਹ": "h", "ੜ": "r", "ਙ": "n", "ਞ": "n",
}
_NUKTA = {"ड़": "r", "ढ़": "rh", "ज़": "z", "फ़": "f", "क़": "k", "ख़": "kh", "ग़": "g", "ਸ਼": "sh", "ਖ਼": "kh", "ਗ਼": "g",
          "ਜ਼": "z", "ਫ਼": "f", "ਲ਼": "l", "क्ष": "ksh", "ज्ञ": "gy"}
_M = {  # dependent vowel signs
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ृ": "ri", "ॉ": "o", "ॅ": "e",
    "ਾ": "a", "ਿ": "i", "ੀ": "i", "ੁ": "u", "ੂ": "u", "ੇ": "e", "ੈ": "ai", "ੋ": "o", "ੌ": "au",
}
_NASAL = set("ंँःਂਁੰ")
_VIRAMA = set("्੍")
_ADDAK = "ੱ"
_DIGITS = str.maketrans("०१२३४५६७८९੦੧੨੩੪੫੬੭੮੯", "01234567890123456789")
_INDIC = re.compile(r"[ऀ-ॿ਀-੿]")


def translit(s):
    """Devanagari/Gurmukhi -> lossy Roman. Roman text passes through untouched."""
    if not _INDIC.search(s): return s
    for k, v in _NUKTA.items(): s = s.replace(k, v + "\x00")  # \x00 = 'consonant already rendered, has inherent a'
    out, i, n = [], 0, len(s)
    while i < n:
        ch = s[i]
        if ch == "\x00": i += 1; continue
        nxt = s[i + 1] if i + 1 < n else ""
        if ch in _C:
            out.append(_C[ch])
            if nxt in _M or nxt in _VIRAMA or nxt == "\x00": pass  # vowel sign / virama decides
            else: out.append("a")
        elif ch in _M: out.append(_M[ch])
        elif ch in _V: out.append(_V[ch])
        elif ch in _NASAL: out.append("n")
        elif ch in _VIRAMA or ch == "़" or ch == "਼": pass
        elif ch == _ADDAK and nxt in _C: out.append(_C[nxt][0])
        else: out.append(ch)
        i += 1
    return re.sub(r"(?<=[a-z])a(?=\s|$)", "", "".join(out))  # schwa deletion at word end: 'kama' -> 'kam'


# spoken-number / digit helpers
_NUMW = {"zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "sifar": 0, "shunya": 0, "ik": 1, "ek": 1, "do": 2, "dui": 2, "tin": 3, "tinn": 3, "teen": 3, "char": 4, "chaar": 4,
         "panj": 5, "paanch": 5, "panch": 5, "chhe": 6, "chhah": 6, "che": 6, "chhe": 6, "satt": 7, "saat": 7, "sat": 7,
         "ath": 8, "aath": 8, "nau": 9, "nao": 9}


def digit_run(s):
    """Longest run of consecutive spoken/written single digits in the text (OTP/card-number reading)."""
    best = cur = 0
    for w in re.findall(r"[a-z]+|\d", s.lower().translate(_DIGITS)):
        if w.isdigit() or w in _NUMW: cur += 1; best = max(best, cur)
        else: cur = 0
    for m in re.findall(r"\d+", s.translate(_DIGITS)): best = max(best, len(m) if len(m) >= 4 else 0)
    return best


# canonical aliases: Roman spellings that translit()/ASR produce for core scam terms
_ALIAS = [
    (r"\bo?t?i?pi\b|\bo\s*t\s*p\b|\bone time password\b|\botp\b", "otp"),
    (r"\bk(e|a)?v?(ai|ay|i)\s*s(i|ee)\b|\bkyc\b|\bk y c\b|\bknow your customer\b", "kyc"),
    (r"\bany\s*desk\w*|\benidesk\w*|\benidaska\b|\bani\s*desk\w*", "anydesk"),
    (r"\bteam\s*viewer\b|\bquick\s*support\b", "quicksupport"),
    (r"\bupi\b|\byupiai\b|\byoo?\s*pi\b", "upi"),
    (r"\baadhaar\b|\baadhar\b|\badhaar\b|\badhar\b", "aadhaar"),
    (r"\bskype\b|\bskaip\w*|\bsakaip\w*", "skype"),
    (r"\bainidaisak\w*|\bainidesk\w*", "anydesk"),
    (r"\bsibiai\b", "cbi"), (r"\barabiai\b|\bar ?bi ?ai\b", "rbi"), (r"\betiem\b", "atm"),
]


def normalize(s):
    """lower-case, Indic -> Roman, canonical scam terms, strip punctuation, collapse ASR repetition loops."""
    s = translit(s.translate(_DIGITS)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    for pat, rep in _ALIAS: s = re.sub(pat, rep, s, flags=re.I)
    s = re.sub(r"\b(\w+)( \1\b){3,}", r"\1", s)          # 'ad ad ad ad ...' hallucination loop -> 'ad'
    return re.sub(r"\s+", " ", s).strip()


def dedupe_overlap(prev_tail, new):
    """Chunks may overlap by ~1 s: drop leading words of `new` that repeat the end of `prev_tail`."""
    a, b = prev_tail.split(), new.split()
    for k in range(min(len(a), len(b), 8), 1, -1):
        if a[-k:] == b[:k]: return " ".join(b[k:])
    return new


def selftest():
    assert translit("ओटीपी") in ("otipi", "otip"), translit("ओटीपी")
    assert normalize("ओटीपी बताइए") .startswith("otp"), normalize("ओटीपी बताइए")
    assert normalize("ਓਟੀਪੀ ਦੱਸੋ").startswith("otp"), normalize("ਓਟੀਪੀ ਦੱਸੋ")
    assert normalize("अद अद अद अद अद अद") == "ad", normalize("अद अद अद अद अद अद")
    assert digit_run("the code is four seven one nine zero two") == 6
    assert digit_run("it's 9478") == 4 and digit_run("hello there") == 0
    assert dedupe_overlap("send me the otp", "the otp right now") == "right now"
    print("text selftest ok")


if __name__ == "__main__":
    selftest()
