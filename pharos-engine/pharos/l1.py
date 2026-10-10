"""L1: fast keyword/pattern layer on normalised text (see text.normalize). Cheap, explainable, high precision.

Each pattern = (intent, weight 1-3, regex). Matches use word boundaries, so 'fir' no longer fires inside
'confirm' (the old Aho-Corasick substring bug). Patterns are written against Roman-normalised text, which
also covers Hindi/Punjabi because text.normalize transliterates them first."""
import re

AUT, FIN, ISO, URG, CRD, REM, THR = ("authority_impersonation", "financial_coercion", "isolation_tactic",
                                      "urgency_pressure", "credential_request", "remote_access_request", "threat")
_V = r"(?:share|tell|read|give|send|enter|provide|confirm|verify|bata\w*|das\w*|dass\w*|bol\w*|daal\w*|dal\w*|pa\w*|de\w*)"
P = [
    # credential_request
    (CRD, 3, rf"\b{_V}\b.{{0,25}}\b(?:otp|cvv|pin|password|passcode)\b"),
    (CRD, 3, rf"\b(?:otp|cvv|pin|password|passcode)\b.{{0,25}}\b{_V}\b"),
    (CRD, 3, r"\b(?:verification|security|six digit|6 digit|nine digit|9 digit|sms)\s+code\b"),
    (CRD, 3, r"\b(?:card number|debit card|credit card|expiry|net ?banking (?:id|password)|upi pin|atm pin)\b"),
    (CRD, 2, r"\b(?:otp|cvv)\b"),
    (CRD, 2, r"\b(?:account (?:number|details|information)|bank details)\b"),
    (CRD, 2, r"\b(?:aadhaar|pan)\b.{0,20}\b(?:number|card|details)\b"),
    # remote access / app install
    (REM, 3, r"\b(?:anydesk|quicksupport|teamviewer|ammyy|rustdesk)\b"),
    (REM, 3, r"\b(?:screen shar\w+|remote access|remote (?:control|support)|take control)\b"),
    (REM, 2, r"\b(?:install|download|daunalod|dawnload)\w*\b.{0,25}\b(?:app|application|apk|tool|software|link)\b"),
    (REM, 2, r"\b(?:apk|play store|click (?:on )?(?:the |this )?link|open (?:the |this )?link|link (?:over|on|via) (?:your )?(?:whatsapp|phone|message))\b"),
    # financial coercion
    (FIN, 3, r"\b(?:safe account|escrow|verification account|secure account|rbi (?:account|verification))\b"),
    (FIN, 3, r"\b(?:processing|registration|security|customs|clearance|handling|insurance|joining|gst|tax) (?:fee|fees|charge|charges|deposit|amount)\b"),
    (FIN, 3, r"\b(?:verification|small|temporary|refundable) (?:payment|deposit|amount|fee)\b"),
    (FIN, 2, r"\b(?:refundable|refunded|wapas (?:mil|kar)\w*|moda?\w*)\b.{0,30}\b(?:payment|amount|deposit|paisa|paise|rupees|rupaye)\b"),
    (FIN, 2, r"\b(?:transfer|deposit|pay|send|jama|bhej\w*|bharo|bharni|paa|pao)\b.{0,30}\b(?:rupees|rupaye|rupay|rs|lakh|lac|crore|hazaar|hazar|thousand|amount|fees?|paise|paisa)\b"),
    (FIN, 2, r"\b(?:guaranteed?|double your money|assured returns?|vip group|lucky draw|lottery|prize|kbc)\b"),
    (FIN, 1, r"\b(?:rupees|rupaye|lakh|crore|hazaar)\b"),
    # authority impersonation
    (AUT, 2, r"\b(?:cbi|central bureau|enforcement directorate|narcotics|ncb|cyber (?:crime|cell|police)|trai|customs|income tax|tax department|gst department|rbi|sebi|supreme court|high court)\b"),
    (AUT, 2, r"\b(?:inspector|sub inspector|police|thana|officer|department|head office|customer care|bank security|fraud (?:team|department|monitoring))\b"),
    (AUT, 1, r"\b(?:calling|bol (?:raha|rahi|reha|rahe)|toh bol|se bol|from)\b.{0,25}\b(?:bank|sbi|hdfc|icici|pnb|axis|amazon|flipkart|paytm|jio|airtel|lic|fedex|dhl|blue dart|india post)\b"),
    # isolation
    (ISO, 3, r"\b(?:do not|don t|dont|mat|na|nahi|never)\b.{0,25}\b(?:tell|inform|share with|batana|batao|dasna|dasso|bataiye)\b.{0,20}\b(?:anyone|anybody|everyone|kisi|kise|family|ghar|parivar|husband|wife|mummy|mama|mom|papa|dad|parents|friends|colleagues|agents?)\b"),
    (ISO, 3, r"\b(?:do not|don t|dont|mat|nahi|na)\b.{0,15}\b(?:disconnect|hang up|cut the call|call kat\w*|kaat\w*|katn\w*)\b"),
    (ISO, 3, r"\b(?:stay on (?:the )?line|keep (?:this|the) call (?:connected|on)|digital (?:custody|arrest|supervision)|video call.{0,30}(?:join|verify|officer))\b"),
    (ISO, 2, r"\b(?:confidential|secret|gopniy|bas (?:ek|ik) baar)\b"),
    # urgency
    (URG, 2, r"\b(?:immediately|right now|right away|at once|turant|abhi|hune|hunne|jaldi|fatafat|asap)\b"),
    (URG, 2, r"\b(?:within|in) (?:the next )?(?:\d+|one|two|three|ten|fifteen|thirty) (?:hours?|minutes?|mins?|ghante|ghanta)\b"),
    (URG, 2, r"\b(?:tonight|today only|aaj (?:hi|raat|shaam)|by evening|last chance|will (?:expire|lapse)|expires? (?:today|in)|offer (?:closes|expires)|aaj hi)\b"),
    # threat / consequence
    (THR, 3, r"\b(?:arrest\w*|warrant|giraft\w*|non ?bailable|jail|handcuff\w*|fir|legal action|police case)\b"),
    (THR, 2, r"\b(?:case (?:is )?(?:registered|filed|darj)|case against|sim .{0,20}(?:blocked|disconnected)|(?:will be|ho jaega|ho jauga|ho jayega) (?:blocked|disconnected|closed|frozen|seized|cancelled|band))\b"),
    (THR, 2, r"\b(?:account (?:will|may) (?:be )?(?:blocked|closed|frozen|remain blocked)|block ho|band ho|freeze|sealed?|penalty|fine of)\b"),
]
_RX = [(i, w, re.compile(p)) for i, w, p in P]
# 'we never ask for your OTP' style warnings: a credential word near one of these is NOT a request
_GUARD = re.compile(r"\b(?:never|do not|don t|dont|not|won t|will not|kabhi nahi|kade nahi|kisi ko mat|nahi (?:poochte|puchte|mangte|maangte|mangde))\b.{0,40}\b(?:asks?|asked|share|give|reveal|tell|poochte|mangte|mangde|dena|dio|dene|bata|dasna)\b")


# Benign-context cues. A delivery rider and a scammer both ask for an OTP; the rider is physically at the door and
# you are usually expecting him, a bank is answering YOUR complaint. Used as features (the model learns the sign).
_PRESENCE = re.compile(r"\b(?:outside|at (?:your|the) (?:gate|door|building|society|pickup)|gate (?:pe|par)|downstairs|come down|coming down|neeche|"
                       r"hand(?:ing)? over|when i hand|in person|at the (?:counter|branch)|visit (?:the |our )?(?:branch|office|centre|center)|branch (?:aa|aana|aaiye)|"
                       r"pickup point|reached)\b")
_FOLLOWUP = re.compile(r"\b(?:you (?:had )?(?:raised|registered|enquired|inquired|called|requested|applied|filed)|your (?:complaint|request|application|booking|appointment|enquiry)|"
                       r"as per your request|regarding your (?:complaint|order|application|booking|appointment)|complaint number|aapne (?:complaint|request)|"
                       r"aapki (?:complaint|request)|you had called)\b")


def context(text):
    """-> (physical-presence cue, responding-to-your-own-request cue) as 0/1"""
    return float(bool(_PRESENCE.search(text))), float(bool(_FOLLOWUP.search(text)))


def _guarded(text, span):
    for g in _GUARD.finditer(text):
        if g.start() - 40 <= span[0] <= g.end() + 40: return True
    return False


def scan(text):
    """text must already be normalised. -> hits [(intent, weight, matched phrase)], per-intent max weight, warn flag"""
    hits, by = [], {}
    for intent, w, rx in _RX:
        for m in rx.finditer(text):
            if intent in (CRD, REM, FIN) and _guarded(text, m.span()): continue
            hits.append((intent, w, m.group(0).strip()))
            by[intent] = max(by.get(intent, 0), w)
    return hits, by, bool(_GUARD.search(text))


# victim-side compliance (local channel): reading digits, agreeing, installing, asking where to pay
_COMPLY = [
    (0.8, re.compile(r"\b(?:the )?(?:otp|code|pin|cvv|number)\b.{0,15}\b(?:is|hai|aa|ae)\b")),
    (0.6, re.compile(r"\b(?:installed|downloaded|installing|downloading|kar liya|ho gaya|dwnld|install ho)\b")),
    (0.6, re.compile(r"\b(?:sending|sent|transferring|transferred|bhej (?:raha|rahi|diya|deta)|paa (?:dinda|denda|deta|dita)|i will (?:pay|send|transfer)|i am (?:sending|paying))\b")),
    (0.4, re.compile(r"\b(?:account number|upi id|give me the (?:account|number|upi)|send me the (?:account|number|link|details))\b")),
    (0.3, re.compile(r"\b(?:okay|ok|theek (?:hai|aa)|haan|yes|sure)\b.{0,20}\b(?:i will|main|let me|doing|opening)\b")),
]


def compliance(text, digits):
    """0..1: how much the local speaker sounds like they are complying with a request."""
    s = max([w for w, rx in _COMPLY if rx.search(text)] or [0.0])
    return max(s, 0.9 if digits >= 4 else 0.0)


def risk_from_hits(by):
    """crude 0..3 risk from L1 alone (used when no learned model is loaded, and as a feature)."""
    strong = sum(1 for i in (CRD, REM, FIN, THR, ISO) if by.get(i, 0) >= 3)
    mid = sum(1 for i in by if by[i] >= 2)
    if by.get(CRD, 0) >= 3 or by.get(REM, 0) >= 3 or (strong >= 2): return 3
    if strong >= 1 or mid >= 2: return 2
    return 1 if by else 0
