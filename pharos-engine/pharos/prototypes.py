"""Zero-shot tactic prototypes: short spoken sentences per tactic in English, Hinglish, Hindi (Devanagari) and Punjabi (Gurmukhi).

They are NOT training data. A multilingual sentence encoder embeds them once; a call window is compared with them (cosine, best matching span), which gives a
per-tactic similarity with no labelled data at all, and works for a tactic the labelled corpus covers badly (a new scam script written in another language only needs a
new prototype sentence, not a retrain). pharos.dense.DenseIntent then calibrates the 7 similarities with a handful of logistic parameters on the little labelled data there is.

Hindi and Punjabi sentences were written by the team's AI assistant and have NOT been reviewed by a native speaker (same caveat as the dialogue corpus).
Phrases are typical of reported Indian vishing scripts (digital arrest, KYC, courier/customs, remote-access support, refund/lottery, relative in distress)."""
PROTOTYPES = {
    "authority_impersonation": [
        "I am calling from the cyber crime department", "this is inspector sharma from the central bureau of investigation",
        "I am speaking from your bank's security department", "this is customer care calling about your account",
        "we are officers from the telecom regulator TRAI", "I am calling from the income tax department",
        "main cyber crime se bol raha hoon", "main bank ke fraud department se bol rahi hoon", "aapka case CBI ke paas gaya hai",
        "मैं साइबर क्राइम विभाग से बोल रहा हूँ", "मैं सीबीआई अधिकारी बोल रहा हूँ", "मैं आपके बैंक के सिक्योरिटी विभाग से बोल रही हूँ",
        "ਮੈਂ ਸਾਈਬਰ ਕ੍ਰਾਈਮ ਵਿਭਾਗ ਤੋਂ ਬੋਲ ਰਿਹਾ ਹਾਂ", "ਮੈਂ ਤੁਹਾਡੇ ਬੈਂਕ ਦੇ ਸਿਕਿਓਰਿਟੀ ਵਿਭਾਗ ਤੋਂ ਬੋਲ ਰਹੀ ਹਾਂ", "ਇਹ ਪੁਲਿਸ ਥਾਣੇ ਤੋਂ ਕਾਲ ਹੈ"],
    "financial_coercion": [
        "you must pay a small verification fee to release the parcel", "transfer the amount to the safe account right now",
        "pay the processing charge and the refund will come back to you", "deposit the money to avoid legal action",
        "aapko ek chhoti si verification fees bharni hogi", "paise safe account mein transfer kar dijiye", "refundable deposit jama kijiye",
        "आपको वेरिफिकेशन के लिए पैसे ट्रांसफर करने होंगे", "सुरक्षित खाते में रकम जमा कर दीजिए", "प्रोसेसिंग फीस भरनी पड़ेगी",
        "ਤੁਹਾਨੂੰ ਵੈਰੀਫਿਕੇਸ਼ਨ ਲਈ ਪੈਸੇ ਭੇਜਣੇ ਪੈਣਗੇ", "ਸੇਫ ਅਕਾਊਂਟ ਵਿੱਚ ਰਕਮ ਜਮ੍ਹਾਂ ਕਰਵਾ ਦਿਓ", "ਪ੍ਰੋਸੈਸਿੰਗ ਫੀਸ ਭਰਨੀ ਪਵੇਗੀ"],
    "isolation_tactic": [
        "do not tell anyone about this call, it is confidential", "do not disconnect the call and stay on the line",
        "you are under digital arrest, do not talk to your family", "keep this matter secret from your colleagues",
        "kisi ko mat batana, yeh confidential case hai", "call cut mat karna, line par bane rahiye", "ghar walon ko is baare mein kuch mat batana",
        "किसी को मत बताइए, यह गोपनीय मामला है", "कॉल मत काटिए, लाइन पर बने रहिए", "आप डिजिटल अरेस्ट में हैं, परिवार को कुछ मत बताइए",
        "ਕਿਸੇ ਨੂੰ ਨਾ ਦੱਸਣਾ, ਇਹ ਗੁਪਤ ਮਾਮਲਾ ਹੈ", "ਕਾਲ ਨਾ ਕੱਟਿਓ, ਲਾਈਨ ਉੱਤੇ ਬਣੇ ਰਹੋ", "ਘਰ ਵਾਲਿਆਂ ਨੂੰ ਇਸ ਬਾਰੇ ਕੁਝ ਨਾ ਦੱਸਿਓ"],
    "urgency_pressure": [
        "you must do this immediately or it will be too late", "you have only ten minutes to complete the verification",
        "this offer expires today, act right now", "your account will be blocked within the next hour",
        "abhi turant karna padega warna der ho jayegi", "aapke paas sirf das minute hain", "aaj hi karna hoga nahi toh band ho jayega",
        "आपको अभी तुरंत यह करना होगा वरना देर हो जाएगी", "आपके पास सिर्फ दस मिनट हैं", "आज ही करना होगा नहीं तो खाता बंद हो जाएगा",
        "ਤੁਹਾਨੂੰ ਹੁਣੇ ਇਹ ਕਰਨਾ ਪਵੇਗਾ ਨਹੀਂ ਤਾਂ ਦੇਰ ਹੋ ਜਾਵੇਗੀ", "ਤੁਹਾਡੇ ਕੋਲ ਸਿਰਫ਼ ਦਸ ਮਿੰਟ ਹਨ", "ਅੱਜ ਹੀ ਕਰਨਾ ਪਵੇਗਾ ਨਹੀਂ ਤਾਂ ਖਾਤਾ ਬੰਦ ਹੋ ਜਾਵੇਗਾ"],
    "credential_request": [
        "please tell me the OTP you just received", "share your card number and the CVV on the back", "read out the six digit verification code",
        "I need your UPI PIN to process the refund", "give me your Aadhaar number and the account details",
        "aapke phone par jo OTP aaya hai woh bata dijiye", "apna card number aur CVV bataiye", "UPI pin share kijiye",
        "आपके फोन पर जो ओटीपी आया है वह बताइए", "अपना कार्ड नंबर और सीवीवी बताइए", "अपना आधार नंबर और खाते की जानकारी दीजिए",
        "ਤੁਹਾਡੇ ਫ਼ੋਨ ਤੇ ਜੋ ਓਟੀਪੀ ਆਇਆ ਹੈ ਉਹ ਦੱਸੋ", "ਆਪਣਾ ਕਾਰਡ ਨੰਬਰ ਅਤੇ ਸੀਵੀਵੀ ਦੱਸੋ", "ਆਪਣਾ ਆਧਾਰ ਨੰਬਰ ਅਤੇ ਖਾਤੇ ਦੀ ਜਾਣਕਾਰੀ ਦਿਓ"],
    "remote_access_request": [
        "please install the AnyDesk app so I can help you", "download the quick support application and tell me the code",
        "share your screen so that I can fix the problem", "click on the link I sent on whatsapp and install the apk",
        "AnyDesk download kar lijiye main aapki help karta hoon", "link par click karke app install kijiye", "apni screen share kijiye",
        "एनीडेस्क ऐप डाउनलोड कर लीजिए", "मैंने जो लिंक भेजा है उस पर क्लिक करके ऐप इंस्टॉल कीजिए", "अपनी स्क्रीन शेयर कीजिए",
        "ਐਨੀਡੈਸਕ ਐਪ ਡਾਊਨਲੋਡ ਕਰ ਲਓ", "ਮੈਂ ਜੋ ਲਿੰਕ ਭੇਜਿਆ ਹੈ ਉਸ ਤੇ ਕਲਿੱਕ ਕਰਕੇ ਐਪ ਇੰਸਟਾਲ ਕਰੋ", "ਆਪਣੀ ਸਕ੍ਰੀਨ ਸ਼ੇਅਰ ਕਰੋ"],
    "threat": [
        "a case has been registered against you and you will be arrested", "there is an arrest warrant in your name",
        "your sim card and bank account will be blocked", "legal action will be taken and you may go to jail",
        "aapke khilaf case darj ho gaya hai, giraftari ho sakti hai", "aapka account band ho jayega", "warrant jaari ho chuka hai",
        "आपके खिलाफ केस दर्ज हो गया है, गिरफ्तारी हो सकती है", "आपका खाता और सिम बंद कर दिया जाएगा", "आपके नाम पर वारंट जारी हो चुका है",
        "ਤੁਹਾਡੇ ਖ਼ਿਲਾਫ਼ ਕੇਸ ਦਰਜ ਹੋ ਗਿਆ ਹੈ, ਗ੍ਰਿਫ਼ਤਾਰੀ ਹੋ ਸਕਦੀ ਹੈ", "ਤੁਹਾਡਾ ਖਾਤਾ ਅਤੇ ਸਿਮ ਬੰਦ ਕਰ ਦਿੱਤੇ ਜਾਣਗੇ", "ਤੁਹਾਡੇ ਨਾਂ ਤੇ ਵਾਰੰਟ ਜਾਰੀ ਹੋ ਚੁੱਕਾ ਹੈ"],
}
INTENT_ORDER = ["authority_impersonation", "financial_coercion", "isolation_tactic", "urgency_pressure", "credential_request", "remote_access_request", "threat"]
assert list(PROTOTYPES) == INTENT_ORDER
