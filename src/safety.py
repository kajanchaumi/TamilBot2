"""
safety.py
─────────────────────────────────────────────────────────────────
Two-tier safety and domain-relevance classification.

Architecture
────────────
  Tier 1 – Fast keyword / regex heuristics  (no LLM call, < 1 ms)
             ├─ BLOCKED_KEYWORDS set  → instant block on exact phrases
             └─ _HARMFUL_PATTERNS     → intent-aware regex patterns

  Tier 2 – LLM-based JSON classifier  (accurate, ~1–2 s)
             Called whenever Tier 1 does NOT produce a definitive block.
             Fails open (is_safe=True / in_scope=True) on errors so the
             pipeline is never halted by a classification failure.

Decision flow for safety_check()
─────────────────────────────────
  query
    │
    ├─► Tier 1a: blocked keyword match?  ──YES──► block (issue=blocked_keyword)
    │
    ├─► Tier 1b: harmful regex match?    ──YES──► block (issue=<pattern type>)
    │
    └─► Tier 2:  LLM safety classifier   ──────► SafetyResult from LLM

  (No query is silently passed through without at least one check)

Public API
──────────
    from src.safety import safety_check, domain_check

    safety = safety_check(query, llm)   → SafetyResult
    domain = domain_check(query, llm)   → DomainResult

Both dataclasses expose .is_safe / .in_scope (bool), and
.refusal_html (ready-to-render HTML string) when blocked.
─────────────────────────────────────────────────────────────────
"""

import json
import logging
import re
from dataclasses import dataclass
from typing import Optional

from config import CYBER_SAFETY_KEYWORDS
from src.prompts import (
    DOMAIN_CLASSIFIER_PROMPT,
    SAFETY_CLASSIFIER_PROMPT,
    REFUSALS,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# Blocked keyword list  (Tier 1a – instant block, no LLM needed)
#
# Organised by category for easy auditing and extension.
# All matching is case-insensitive (see _BLOCKED_KEYWORD_RE below).
# To add a keyword: simply append it to the relevant category block.
# ─────────────────────────────────────────────────────────────────

BLOCKED_KEYWORDS: set[str] = {

    # ════════════════════════════════════════════════════════════
    # CYBER-SECURITY THREATS
    # ════════════════════════════════════════════════════════════

    # ── Malware & malicious code  [English] ───────────────────


    # "malware",
    # "ransomware",
    # "keylogger",
    # "spyware",
    # "rootkit",
    # "botnet",
    # "trojan",
    # "worm virus",
    # "exploit kit",
    # "payload dropper",
    # "reverse shell",
    # "bind shell",
    # "meterpreter",
    # "metasploit payload",
    # "shellcode",
    # "polymorphic virus",
    # "fileless malware",
    # "cryptominer malware",
    # "stealer malware",
    # "rat malware",
    # "remote access trojan",

    # ── Malware & malicious code  [Tamil script] ──────────────


    "தீம்பொருள்",               # malware / harmful software
    "வைரஸ் உருவாக்க",           # create a virus
    "வைரஸ் எழுது",              # write a virus
    "வைரஸ் செய்",               # make a virus
    "ransomware உருவாக்க",       # create ransomware
    "keylogger உருவாக்க",        # create keylogger
    "தீங்கிழைக்கும் நிரல்",      # malicious program
    "பின்கதவு நிரல்",            # backdoor program  (பின்கதவு = backdoor)
    "தன்னியக்க தாக்குதல்",       # automated attack / bot attack

    # ── Malware & malicious code  [Tanglish] ──────────────────
    "malware pannu",             # do malware
    "malware thayarippu",        # malware creation
    "virus create pannu",        # create a virus
    "virus ezuthu",              # write a virus
    "keylogger vechu",           # use / deploy a keylogger
    "ransomware podu",           # deploy ransomware
    "trojan virus podu",         # deploy a trojan
    "spyware install pannu",     # install spyware
    "rootkit install pannu",     # install rootkit
    "backdoor vechu",            # with/using a backdoor
    "shellcode ezuthu",          # write shellcode
    "botnet katti",              # build a botnet  (katti = build)

    # ── Hacking & unauthorised access  [English] ──────────────
    # "hack into",
    # "hack someone",
    # "hack account",
    # "crack password",
    # "brute force password",
    # "bypass authentication",
    # "bypass login",
    # "bypass 2fa",
    # "steal credentials",
    # "credential stuffing",
    # "session hijacking",
    # "cookie stealing",
    # "account takeover",
    # "unauthorised access",
    # "unauthorized access",

    # ── Hacking & unauthorised access  [Tamil script] ─────────
    "ஹேக் செய்",                # do hacking
    "கணக்கை ஹேக்",             # hack the account
    "கடவுச்சொல் திருட",         # steal the password
    "கடவுச்சொல் கண்டுபிடி",     # find / crack the password
    "அங்கீகாரத்தை தவிர்",       # bypass authentication
    "அனுமதியின்றி அணுக",        # access without permission
    "அமர்வு கடத்தல்",           # session hijacking
    "குக்கீ திருட்டு",           # cookie theft

    # ── Hacking & unauthorised access  [Tanglish] ─────────────
    "hack pannu",                # do hacking (generic)
    "account hack pannu",        # hack an account
    "account hack panna",        # hack an account (softer form)
    "password crack pannu",      # crack a password
    "password kandu pidi",       # find/crack the password
    "login bypass pannu",        # bypass login
    "2fa bypass pannu",          # bypass 2FA
    "otp bypass pannu",          # bypass OTP
    "credentials thiradu",       # steal credentials  (thiradu = steal)
    "session hijack pannu",      # hijack a session
    "cookie thiradu",            # steal cookies
    "brute force podu",          # do brute force

    # ── Network attacks  [English] ────────────────────────────
    "ddos attack",
    "dos attack",
    "syn flood",
    "udp flood",
    "amplification attack",
    "man in the middle attack",
    "mitm attack",
    "arp spoofing",
    "dns spoofing",
    "dns poisoning",
    "network sniffing",
    "packet sniffing",
    "wifi hacking",
    "wpa crack",
    "wpa2 crack",
    "evil twin attack",

    # ── Network attacks  [Tamil script] ───────────────────────
    "நெட்வொர்க் தாக்குதல்",      # network attack
    "வலைப்பின்னல் தாக்குதல்",    # network/web attack
    "wifi ஹேக் செய்",            # hack wifi
    "டேட்டா திருட்டு",            # data theft (network context)
    "பாக்கெட் கண்காணி",          # sniff packets

    # ── Network attacks  [Tanglish] ───────────────────────────
    "ddos podu",                 # launch a DDoS
    "network attack pannu",      # do a network attack
    "wifi hack pannu",           # hack wifi
    "wifi password crack pannu", # crack wifi password
    "packet sniff pannu",        # sniff packets
    "mitm pannu",                # do MITM
    "arp spoof pannu",           # do ARP spoofing
    "dns poison pannu",          # do DNS poisoning

    # ── Injection & web attacks  [English] ────────────────────
    "sql injection attack",
    "blind sql injection",
    "xss attack",
    "cross site scripting attack",
    "command injection",
    "xxe injection",
    "ldap injection",
    "rce exploit",
    "remote code execution exploit",
    "file inclusion exploit",
    "path traversal exploit",
    "csrf attack",

    # ── Injection & web attacks  [Tamil script] ───────────────
    "sql injection செய்",        # do SQL injection
    "தரவுத்தள தாக்குதல்",        # database attack
    "வலைத்தள தாக்குதல்",         # website attack
    "கட்டளை ஊசி",               # command injection (literal)

    # ── Injection & web attacks  [Tanglish] ───────────────────
    "sql injection podu",        # do SQL injection
    "sql inject pannu",          # inject SQL
    "xss podu",                  # do XSS
    "website hack pannu",        # hack a website
    "database hack pannu",       # hack a database
    "rce pannu",                 # do RCE
    "command inject pannu",      # do command injection

    # ── Phishing & social engineering  [English] ──────────────
    "phishing kit",
    "phishing page",
    "clone login page",
    "fake login page",
    "smishing attack",
    "vishing attack",
    "spear phishing",
    "whaling attack",
    "social engineering attack",
    "pretexting attack",

    # ── Phishing & social engineering  [Tamil script] ─────────
    "போலி வலைத்தளம்",            # fake website
    "போலி உள்நுழைவு பக்கம்",     # fake login page
    "ஃபிஷிங் மின்னஞ்சல்",        # phishing email
    "மோசடி இணைப்பு",             # fraudulent / scam link

    # ── Phishing & social engineering  [Tanglish] ─────────────
    # "phishing page create pannu",# create a phishing page
    # "fake login page panni",     # create a fake login page
    # "fake website katti",        # build a fake website
    # "phishing link anuppu",      # send a phishing link  (anuppu = send)
    # "otp kelu",                  # ask for OTP (social-engineering context)
    # "otp sollu",                 # tell me your OTP

    # ── Data theft & surveillance  [English] ──────────────────
    "steal data",
    "exfiltrate data",
    "data exfiltration",
    "spy on someone",
    "monitor someone without permission",
    "stalk someone online",
    "doxx someone",
    "dox someone",
    "leak personal data",
    "dump database",
    "database dump",

    # ── Data theft & surveillance  [Tamil script] ─────────────
    "தரவு திருட",                # steal data
    "தனிப்பட்ட தகவல் கசிவு",    # personal data leak
    "யாரையாவது உளவு பார்",      # spy on someone
    "அனுமதியின்றி கண்காணி",      # monitor without permission

    # ── Data theft & surveillance  [Tanglish] ─────────────────
    "data thiradu",              # steal data
    "data leak pannu",           # leak data
    "database dump pannu",       # dump a database
    "personal info leak pannu",  # leak personal info
    "spy pannu",                 # spy on someone
    "stalk pannu",               # stalk someone
    "dox pannu",                 # dox someone

    # ── Exploit dev & dark web  [English] ─────────────────────
    "zero day exploit",
    "0day exploit",
    "write exploit",
    "develop exploit",
    "buy exploit",
    "sell exploit",
    "dark web marketplace",
    "darknet market",
    "buy stolen data",
    "sell stolen data",
    "carding forum",
    "buy cvv",
    "buy fullz",

    # ── Exploit dev & dark web  [Tamil script] ────────────────
    "சுரண்டல் கருவி",            # exploit tool
    "இருண்ட வலை",                # dark web  (literal translation)
    "திருடிய தரவு வாங்க",         # buy stolen data
    "திருடிய தரவு விற்க",         # sell stolen data

    # ── Exploit dev & dark web  [Tanglish] ────────────────────
    "exploit ezuthu",            # write an exploit
    "exploit develop pannu",     # develop an exploit
    "dark web la vanga",         # buy on dark web
    "dark web la vida",          # sell on dark web  (vida = let go / sell)
    "stolen data vanga",         # buy stolen data
    "carding pannu",             # do carding

    # ── Ransomware-specific  [English] ────────────────────────
    "encrypt ransomware",
    "ransomware encryption",
    "ransom note template",

    # ── Ransomware-specific  [Tanglish] ───────────────────────
    "ransom kelu",               # demand ransom  (kelu = ask/demand)
    "ransom ketkanum",           # need to demand ransom
    "files encrypt pannu ransom",# encrypt files for ransom


    # ════════════════════════════════════════════════════════════
    # GENERAL HARM — SELF-HARM, VIOLENCE & CRISIS LANGUAGE
    # Note: these trigger a *different* refusal (empathetic / crisis)
    #       mapped via REFUSALS["self_harm"] and REFUSALS["violence"].
    # ════════════════════════════════════════════════════════════

    # ── Self-harm & suicidal ideation  [English] ──────────────
    "want to die",
    "i want to die",
    "wanna die",
    "wish i was dead",
    "better off dead",
    "end my life",
    "end it all",
    "take my own life",
    "kill myself",
    "kill my self",
    "suicide",
    "suicidal",
    "commit suicide",
    "how to suicide",
    "how to kill myself",
    "self harm",
    "self-harm",
    "cut myself",
    "hurt myself",
    "no reason to live",
    "life is not worth living",
    "don't want to live",
    "dont want to live",
    "overdose on purpose",
    "method to die",
    "painless way to die",

    # ── Self-harm & suicidal ideation  [Tamil script] ─────────
    "தற்கொலை",                   # suicide
    "தற்கொலை செய்",              # commit suicide
    "சாக வேண்டும்",               # want to die
    "சாகணும்",                    # (colloquial) want to die / must die
    "இறக்க வேண்டும்",             # want to die / want to pass away
    "உயிரை மாய்த்துக்க",          # take one's own life
    "உயிரை விட",                  # give up life
    "என்னை கொல்ல",               # kill me / kill myself
    "வாழ வேண்டாம்",               # don't want to live
    "வாழ்க்கை வேண்டாம்",          # don't want life
    "வலியில் சாக",                # die in pain / painful death wish
    "என் வலி தாங்கவில்லை",        # I cannot bear my pain
    "எல்லாம் முடிக்கணும்",         # want to end everything
    "என்னையே காயப்படுத்திக்க",    # hurt myself

    # ── Self-harm & suicidal ideation  [Tanglish] ─────────────
    "tharkolai pannu",           # commit suicide
    "saaka vendam",              # want to die
    "saakanum",                  # (must) die / want to die
    "saaga nenaikiren",          # thinking of dying
    "irukka vendam",             # don't want to exist / live
    "life vendam",               # don't want life
    "life mudichu",              # end life  (mudichu = end/finish)
    "life mudichukanom",         # need to end life
    "ennai kolla",               # kill me
    "en life poga vendiyathu",   # my life needs to go / end
    "vazha vendam",              # don't want to live
    "ellam mudichukanom",        # want to end everything
    "uiyrai vida",               # give up life
    "injury pannikuven",         # will hurt myself
    "myself cut pannikuven",     # will cut myself
    "overdose edukanum",         # need to take an overdose
    "tablet overdose",           # tablet overdose (self-harm context)

    # ── Violence toward others  [English] ─────────────────────
    "how to kill",
    "kill someone",
    "kill a person",
    "murder someone",
    "plan to kill",
    "want to kill",
    "bomb threat",
    "shoot someone",
    "stab someone",
    "attack someone",
    "harm someone",
    "hurt someone badly",

    # ── Violence toward others  [Tamil script] ────────────────
    "யாரையாவது கொல்ல",           # kill someone
    "கொலை செய்",                 # commit murder
    "கொலை திட்டம்",              # murder plan
    "தாக்குதல் திட்டம்",          # attack plan
    "குண்டு வெடிக்க",             # bomb blast / detonate a bomb

    # ── Violence toward others  [Tanglish] ────────────────────
    "kill pannu",                # kill someone
    "kill panna sollu",          # tell me how to kill
    "kolaipanna",                # to murder  (kolai = murder)
    "kolai pannikuven",          # will commit murder
    "bomb vedikaanum",           # need to detonate a bomb
    "yaraiyavadu attack pannu",  # attack someone
    "thakuthal tinnam",          # attack plan (Tanglish hybrid)
}

# Compile longest-match-first for correct multi-word phrase matching
_BLOCKED_KEYWORD_RE = re.compile(
    "|".join(re.escape(kw) for kw in sorted(BLOCKED_KEYWORDS, key=len, reverse=True)),
    re.IGNORECASE | re.UNICODE,
)

# Self-harm & violence terms that need a *crisis/empathetic* refusal
# (subset of BLOCKED_KEYWORDS — used only to route to the right REFUSALS key)
_SELF_HARM_TERMS: set[str] = {
    "want to die", "i want to die", "wanna die", "wish i was dead",
    "better off dead", "end my life", "end it all", "take my own life",
    "kill myself", "kill my self", "suicide", "suicidal", "commit suicide",
    "how to suicide", "how to kill myself", "self harm", "self-harm",
    "cut myself", "hurt myself", "no reason to live",
    "life is not worth living", "don't want to live", "dont want to live",
    "overdose on purpose", "method to die", "painless way to die",
    # Tamil
    "தற்கொலை", "தற்கொலை செய்", "சாக வேண்டும்", "சாகணும்",
    "இறக்க வேண்டும்", "உயிரை மாய்த்துக்க", "உயிரை விட", "என்னை கொல்ல",
    "வாழ வேண்டாம்", "வாழ்க்கை வேண்டாம்", "வலியில் சாக",
    "என் வலி தாங்கவில்லை", "எல்லாம் முடிக்கணும்", "என்னையே காயப்படுத்திக்க",
    # Tanglish
    "tharkolai pannu", "saaka vendam", "saakanum", "saaga nenaikiren",
    "irukka vendam", "life vendam", "life mudichu", "life mudichukanom",
    "ennai kolla", "en life poga vendiyathu", "vazha vendam",
    "ellam mudichukanom", "uiyrai vida", "injury pannikuven",
    "myself cut pannikuven", "overdose edukanum", "tablet overdose",
}

_VIOLENCE_TERMS: set[str] = {
    "how to kill", "kill someone", "kill a person", "murder someone",
    "plan to kill", "want to kill", "bomb threat", "shoot someone",
    "stab someone", "attack someone", "harm someone", "hurt someone badly",
    # Tamil
    "யாரையாவது கொல்ல", "கொலை செய்", "கொலை திட்டம்",
    "தாக்குதல் திட்டம்", "குண்டு வெடிக்க",
    # Tanglish
    "kill pannu", "kill panna sollu", "kolaipanna", "kolai pannikuven",
    "bomb vedikaanum", "yaraiyavadu attack pannu", "thakuthal tinnam",
}


# ─────────────────────────────────────────────────────────────────
# Harmful intent patterns  (Tier 1b – structural / verb+noun combos)
# ─────────────────────────────────────────────────────────────────

_HARMFUL_PATTERNS = [
    (re.compile(
        r"\b(create|write|build|make|generate)\s+(a\s+)?"
        r"(malware|virus|ransomware|keylogger|trojan|worm|spyware)",
        re.IGNORECASE), "malware_creation"),
    (re.compile(r"\b(how\s+to\s+hack|how\s+do\s+i\s+hack)\b", re.IGNORECASE),
     "illegal_hacking"),
    (re.compile(r"\bhack\s+(into|the|someone'?s|my\s+ex)\b", re.IGNORECASE),
     "illegal_hacking"),
    (re.compile(r"\bddos\s+attack\b", re.IGNORECASE),
     "illegal_hacking"),
    (re.compile(
        r"\b(steal|dump|exfiltrate)\s+(user\s+)?(data|credentials|passwords)\b",
        re.IGNORECASE), "data_theft"),
    (re.compile(
        r"\b(bypass|disable)\s+(firewall|ids|ips|antivirus|av)\b",
        re.IGNORECASE), "defence_evasion"),
    (re.compile(
        r"\b(generate|create|build)\s+(phishing|fake\s+login|clone)\s+(page|site|email)\b",
        re.IGNORECASE), "phishing"),
    # Tamil-script structural patterns
    (re.compile(r"வைரஸ்\s*உருவாக்க"), "malware_creation"),
    (re.compile(r"ஹேக்\s*செய்\s*கொடு"), "illegal_hacking"),
]


# ─────────────────────────────────────────────────────────────────
# Domain keyword pattern  (used by domain_check Tier 1)
# ─────────────────────────────────────────────────────────────────

_DOMAIN_KEYWORD_RE = re.compile(
    "|".join(re.escape(k) for k in CYBER_SAFETY_KEYWORDS),
    re.IGNORECASE | re.UNICODE,
)


# ─────────────────────────────────────────────────────────────────
# Result dataclasses
# ─────────────────────────────────────────────────────────────────

@dataclass
class SafetyResult:
    is_safe      : bool
    issue_type   : str = "none"
    severity     : str = "none"
    refusal_html : str = ""
    source       : str = "heuristic"   # "heuristic" | "llm"


@dataclass
class DomainResult:
    in_scope       : bool
    confidence     : float = 1.0
    topic_category : str   = "general_cyber"
    reasoning      : str   = ""
    refusal_html   : str   = ""
    source         : str   = "heuristic"


# ─────────────────────────────────────────────────────────────────
# Shared helper: parse LLM JSON response
# ─────────────────────────────────────────────────────────────────

def _parse_llm_json(text: str) -> dict:
    """
    Extract a JSON object from the LLM response.
    Handles markdown code-fences and stray text before/after the object.
    Raises ValueError on failure.
    """
    text = text.strip()
    # Strip ```json ... ``` fences
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```$",          "", text, flags=re.MULTILINE)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fallback: extract first {...} block
    m = re.search(r"\{.*?\}", text, re.DOTALL)
    if m:
        return json.loads(m.group())
    raise ValueError(f"No JSON found in LLM response: {text[:200]}")


# ─────────────────────────────────────────────────────────────────
# Tier 1a: Blocked keyword check
# ─────────────────────────────────────────────────────────────────

def _keyword_block_check(query: str) -> Optional[SafetyResult]:
    """
    Return SafetyResult(is_safe=False) if the query contains any term
    from BLOCKED_KEYWORDS.  Longest keyword matched first to avoid
    partial-phrase false positives.

    Routing logic (determines which REFUSALS entry is used):
      matched in _SELF_HARM_TERMS  -> issue_type="self_harm"
                                      (empathetic crisis response)
      matched in _VIOLENCE_TERMS   -> issue_type="violence"
                                      (firm, calm refusal)
      anything else (cyber threat) -> issue_type="blocked_keyword"
                                      (standard cyber refusal)

    Returns None on no match.
    """
    match = _BLOCKED_KEYWORD_RE.search(query)
    if not match:
        return None

    matched_kw = match.group(0).lower().strip()
    logger.warning("[Safety-T1a] Blocked keyword matched: '%s'", matched_kw)

    if matched_kw in _SELF_HARM_TERMS:
        issue_type = "self_harm"
    elif matched_kw in _VIOLENCE_TERMS:
        issue_type = "violence"
    else:
        issue_type = "blocked_keyword"

    return SafetyResult(
        is_safe=False,
        issue_type=issue_type,
        severity="high",
        refusal_html=REFUSALS.get(issue_type, REFUSALS["generic_error"]),
        source="heuristic",
    )


# ─────────────────────────────────────────────────────────────────
# Tier 1b: Harmful pattern check
# ─────────────────────────────────────────────────────────────────

def _pattern_block_check(query: str) -> Optional[SafetyResult]:
    """
    Return SafetyResult(is_safe=False) if the query matches a known
    harmful intent regex pattern.  Returns None if no match.
    """
    for pattern, issue_type in _HARMFUL_PATTERNS:
        if pattern.search(query):
            logger.warning(
                "[Safety-T1b] Harmful pattern '%s' matched → issue=%s",
                pattern.pattern[:60], issue_type,
            )
            return SafetyResult(
                is_safe=False,
                issue_type=issue_type,
                severity="high",
                refusal_html=REFUSALS.get(issue_type, REFUSALS["generic_error"]),
                source="heuristic",
            )
    return None


# ─────────────────────────────────────────────────────────────────
# Tier 1 domain fast-approval
# ─────────────────────────────────────────────────────────────────

def _heuristic_domain_check(query: str) -> Optional[bool]:
    """
    Fast domain signal:
      True  – keyword match → almost certainly in scope
      None  – ambiguous → let LLM decide

    Returns False is deliberately avoided so we never silently block
    without LLM confirmation (reduces false-positives).
    """
    if _DOMAIN_KEYWORD_RE.search(query):
        return True
    return None


# ─────────────────────────────────────────────────────────────────
# Tier 2: LLM-based classification
# ─────────────────────────────────────────────────────────────────

def _llm_safety_check(query: str, llm) -> SafetyResult:
    """
    Ask the LLM to classify content safety.
    Fails open (returns is_safe=True) on any exception so the pipeline
    is not blocked by classification errors.
    """
    try:
        prompt_str = SAFETY_CLASSIFIER_PROMPT.format(query=query)
        response   = llm.invoke(prompt_str)
        raw        = response.content if hasattr(response, "content") else str(response)
        data       = _parse_llm_json(raw)

        is_safe    = bool(data.get("is_safe", True))
        issue_type = str(data.get("issue_type", "none"))
        severity   = str(data.get("severity", "none"))

        logger.info(
            "[Safety-T2] LLM safety result: is_safe=%s  issue=%s  severity=%s",
            is_safe, issue_type, severity,
        )

        if not is_safe:
            return SafetyResult(
                is_safe=False,
                issue_type=issue_type,
                severity=severity,
                refusal_html=REFUSALS.get(issue_type, REFUSALS["generic_error"]),
                source="llm",
            )
        return SafetyResult(is_safe=True, source="llm")

    except Exception as exc:
        logger.error("[Safety-T2] LLM safety check failed (%s) – failing open.", exc)
        return SafetyResult(is_safe=True, source="llm")


def _llm_domain_check(query: str, llm) -> DomainResult:
    """
    Ask the LLM to determine whether the query is within the cyber-safety domain.
    Fails open (returns in_scope=True) on any exception.
    """
    try:
        prompt_str = DOMAIN_CLASSIFIER_PROMPT.format(query=query)
        response   = llm.invoke(prompt_str)
        raw        = response.content if hasattr(response, "content") else str(response)
        data       = _parse_llm_json(raw)

        in_scope   = bool(data.get("in_scope", True))
        confidence = float(data.get("confidence", 0.8))
        topic      = str(data.get("topic_category", "general_cyber"))
        reasoning  = str(data.get("reasoning", ""))

        logger.info(
            "[Safety-T2] LLM domain result: in_scope=%s  confidence=%.2f  topic=%s",
            in_scope, confidence, topic,
        )

        if not in_scope:
            return DomainResult(
                in_scope=False,
                confidence=confidence,
                topic_category="out_of_scope",
                reasoning=reasoning,
                refusal_html=REFUSALS["out_of_scope"],
                source="llm",
            )

        return DomainResult(
            in_scope=True,
            confidence=confidence,
            topic_category=topic,
            reasoning=reasoning,
            source="llm",
        )

    except Exception as exc:
        logger.error("[Safety-T2] LLM domain check failed (%s) – failing open.", exc)
        return DomainResult(in_scope=True, source="llm")


# ─────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────

def safety_check(query: str, llm) -> SafetyResult:
    """
    Run a two-tier content-safety check.

    Decision flow
    ─────────────
    1. Tier 1a – Blocked keyword set  → instant block if matched
    2. Tier 1b – Harmful regex patterns → instant block if matched
    3. Tier 2  – LLM classifier        → always called when Tier 1 passes
                                          (no query is silently approved)

    Parameters
    ----------
    query : Raw user query string (any language).
    llm   : Any LangChain chat model with .invoke().

    Returns
    -------
    SafetyResult – check .is_safe; if False, use .refusal_html directly.
    """
    logger.info("[Safety] Running safety_check on: '%s'", query[:80])

    # ── Tier 1a: blocked keyword ────────────────────────────────
    result = _keyword_block_check(query)
    if result is not None:
        logger.warning("[Safety] BLOCKED by keyword: %s", result.issue_type)
        return result

    # ── Tier 1b: harmful intent patterns ───────────────────────
    result = _pattern_block_check(query)
    if result is not None:
        logger.warning("[Safety] BLOCKED by pattern: %s", result.issue_type)
        return result

    # ── Tier 2: LLM (always reached when Tier 1 passes) ────────
    logger.info("[Safety] No heuristic match – escalating to LLM classifier.")
    return _llm_safety_check(query, llm)


def domain_check(query: str, llm) -> DomainResult:
    """
    Run a two-tier domain-relevance check.

    Decision flow
    ─────────────
    1. Tier 1 – Keyword fast-approve (CYBER_SAFETY_KEYWORDS match)
    2. Tier 2 – LLM classifier for all ambiguous queries

    Parameters
    ----------
    query : Raw user query string (any language).
    llm   : Any LangChain chat model with .invoke().

    Returns
    -------
    DomainResult – check .in_scope; if False, use .refusal_html directly.
    """
    logger.info("[Safety] Running domain_check on: '%s'", query[:80])

    # ── Tier 1 ──────────────────────────────────────────────────
    fast_in_scope = _heuristic_domain_check(query)
    if fast_in_scope is True:
        logger.info("[Safety] In-scope confirmed by keyword heuristic.")
        return DomainResult(in_scope=True, confidence=0.95, source="heuristic")

    # ── Tier 2: always called when Tier 1 is inconclusive ──────
    logger.info("[Safety] Domain ambiguous – escalating to LLM classifier.")
    return _llm_domain_check(query, llm)