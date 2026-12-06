"""Rule-based message analysis. This is NOT machine learning.

Hand-written patterns with hand-set weights, English only (other languages and
transliterated text are not covered). The score is an ordinal indicator, not a
probability. Patterns that say "never share your OTP" are skipped, because
legitimate companies write exactly that.
"""
import re
from dataclasses import dataclass
from typing import Sequence

from .heuristics import BRAND_DOMAINS, Finding, HeuristicResult
from .ml.feature_extraction import is_shortener_host, parse_url_host
from .risk_engine import EmbeddedLink
from .schemas import Verdict

_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"'\)\]]+")
_NEGATION = re.compile(
    r"\b(?:do\s+not|don't|dont|never|won't|wont|will\s+not|cannot|can't)\b[\w\s,'-]{0,18}$", re.I
)

_OTP = (r"(?:otp|one[- ]?time[- ](?:pass(?:word|code)|pin|code)|pin|mpin|cvv|cvc|"
        r"verification code|security code|passcode)")
_SECRET_VERBS = r"(?:share|send|tell|give|provide|forward|read out|reply with)"
_CRED = (r"(?:password|login details|login credentials|credentials|card number|card details|"
         r"bank details|account number|account details|security question|social security|ssn)")
_CRED_VERBS = r"(?:enter|re-?enter|confirm|verify|provide|send|submit|share|give)"

_BRAND_DISPLAY = {"sbi": "SBI", "hdfc": "HDFC", "icici": "ICICI", "irctc": "IRCTC",
                  "paypal": "PayPal", "phonepe": "PhonePe", "linkedin": "LinkedIn",
                  "whatsapp": "WhatsApp"}


@dataclass(frozen=True)
class Rule:
    id: str
    severity: str
    points: int
    message: str
    pattern: re.Pattern
    negatable: bool = False


def _rule(rid, severity, points, message, pattern, negatable=False) -> Rule:
    return Rule(rid, severity, points, message, re.compile(pattern, re.I), negatable)


RULES = [
    _rule("otp_request", "high", 35,
          "The message asks you to share a one-time code or PIN, which legitimate companies never do.",
          rf"\b{_SECRET_VERBS}\b\W+(?:\w+\W+){{0,4}}?\b{_OTP}\b", negatable=True),
    _rule("credential_request", "high", 30,
          "The message asks you to provide or confirm sensitive login or account details.",
          rf"\b{_CRED_VERBS}\b\W+(?:\w+\W+){{0,3}}?\b{_CRED}\b", negatable=True),
    _rule("remote_access_request", "high", 30,
          "The message asks you to install a remote-access tool, a common tech-support scam.",
          r"\b(?:install|download|open|use|start)\b[^.!?\n]{0,30}?\b"
          r"(?:anydesk|teamviewer|quick\s?support|ultraviewer|ammyy)\b"),
    _rule("risky_payment_method", "medium", 25,
          "The message asks for payment by gift card, cryptocurrency or wire transfer, which is typical of scams.",
          r"\b(?:pay|send|buy|purchase|transfer|deposit)\b\W+(?:\w+\W+){0,6}?\b"
          r"(?:gift\s+cards?|bitcoin|crypto(?:currency)?|western\s+union|moneygram|wire\s+transfer|usdt)\b"),
    _rule("reward_lottery", "medium", 25,
          "The message claims you won a prize or reward, a common scam tactic.",
          r"\byou(?:'ve|\s+have)?\s+(?:just\s+)?(?:won|been\s+selected|been\s+chosen)\b"
          r"|\b(?:lottery|jackpot|lucky\s+(?:winner|draw)|cash\s+prize|free\s+gift)\b"
          r"|\bclaim\s+your\s+(?:prize|reward|gift|winnings|cash|bonus)\b"
          r"|\byou(?:'re|\s+are)\s+(?:a\s+)?winner\b"),
    _rule("account_threat", "medium", 20,
          "The message threatens that an account or card will be blocked, or reports suspicious activity.",
          r"\b(?:account|card|sim|wallet|access|profile|service)\b[^.!?\n]{0,40}?\b"
          r"(?:will be|has been|have been|is being|is|are)\s+(?:temporarily\s+|permanently\s+)?"
          r"(?:suspended|blocked|closed|locked|disabled|deactivated|terminated|limited|restricted|frozen)\b"
          r"|\b(?:suspicious|unusual|unauthori[sz]ed)\s+(?:activity|login|sign-?in|access|transaction)\b"),
    _rule("payment_request", "medium", 20,
          "The message asks you to pay a fee or charge to receive something.",
          r"\b(?:pay|send|transfer|deposit|remit)\b[^.!?\n]{0,40}?\b"
          r"(?:fees?|charges?|tax|duty|duties|clearance|processing|registration)\b"),
    _rule("investment_guarantee", "medium", 20,
          "The message promises guaranteed or risk-free investment returns.",
          r"\bguaranteed\s+(?:profits?|returns?|income)\b|\bdouble\s+your\s+(?:money|investment)\b"
          r"|\brisk[- ]free\s+(?:investment|profit|returns?)\b"),
    _rule("authority_impersonation", "medium", 20,
          "The message claims to come from an authority (police, tax, customs, bank) and uses pressure.",
          r"\bthis\s+is\s+(?:the\s+)?(?:police|cyber\s?crime|tax|customs|immigration|court|bank|fraud|"
          r"security|support)\b[^.!?\n]{0,25}?\b(?:department|team|officer|division|branch|desk)\b"
          r"|\b(?:arrest\s+warrant|legal\s+action\s+will\s+be\s+taken)\b"),
    _rule("secrecy_pressure", "medium", 15,
          "The message tells you to keep it secret, a common social-engineering tactic.",
          r"\b(?:do\s+not|don't|dont|never)\s+(?:tell|inform|discuss(?:\s+this)?\s+with)\s+"
          r"(?:anyone|anybody|your\s+(?:bank|family|friends?|manager))\b"
          r"|\bkeep\s+(?:this|it)\s+(?:a\s+)?(?:secret|confidential|private)\b"),
    _rule("delivery_issue", "medium", 15,
          "The message reports a delivery problem, a common lure for fake fee or login pages.",
          r"\b(?:parcel|package|delivery|shipment|courier)\b[^.!?\n]{0,60}?\b"
          r"(?:held|on\s+hold|failed|could\s+not\s+be\s+delivered|undelivered|returned|customs|"
          r"redeliver|re-?schedule|incomplete\s+address)\b"),
    _rule("urgency", "low", 8,
          "The message uses urgency to pressure you into acting quickly.",
          r"\b(?:urgent(?:ly)?|immediately|right\s+away|asap|act\s+now|final\s+(?:warning|notice)|"
          r"last\s+chance|within\s+\d+\s*(?:hours?|hrs?|minutes?|mins?)|expires?\s+(?:today|soon|in)|"
          r"today\s+only)\b"),
]


def extract_urls(text: str, limit: int = 5) -> list[str]:
    """Links found in a message (max 'limit'). 'www.' links are assumed to be https."""
    found: list[str] = []
    for match in _URL_RE.finditer(text):
        url = match.group(0).rstrip(".,;:!?")
        if url.lower().startswith("www."):
            url = "https://" + url
        if url not in found:
            found.append(url)
        if len(found) >= limit:
            break
    return found


def _fires(rule: Rule, text: str) -> bool:
    for match in rule.pattern.finditer(text):
        if rule.negatable and _NEGATION.search(text[max(0, match.start() - 40):match.start()]):
            continue  # e.g. "never share your OTP" is a warning, not a request
        return True
    return False


def analyze_text(text: str, links: Sequence[EmbeddedLink] = ()) -> HeuristicResult:
    text = text.replace("\u2019", "'")
    findings = [Finding(r.id, r.severity, r.points, r.message) for r in RULES if _fires(r, text)]

    if links:
        prose = _URL_RE.sub(" ", text).lower()   # brand names in the text, not inside links
        link_domains = [parse_url_host(l.url).registered_domain for l in links]
        for brand, official in BRAND_DOMAINS.items():
            if re.search(rf"\b{re.escape(brand)}\b", prose) and not any(d in official for d in link_domains):
                name = _BRAND_DISPLAY.get(brand, brand.capitalize())
                findings.append(Finding(
                    "brand_link_mismatch", "high", 30,
                    f"The message mentions {name}, but its link does not go to an official {name} website."))
                break
        if any(l.verdict in (Verdict.SUSPICIOUS, Verdict.MALICIOUS) for l in links):
            findings.append(Finding("link_flagged", "high", 30,
                                    "A link in this message was flagged as suspicious by our link checks."))
        if any(is_shortener_host(parse_url_host(l.url).hostname) for l in links):
            findings.append(Finding("link_shortener", "medium", 12,
                                    "The message contains a shortened link, which hides the real destination."))

    findings.sort(key=lambda f: (-f.points, f.id))
    return HeuristicResult(score=min(100, sum(f.points for f in findings)), findings=findings)