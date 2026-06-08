"""
url_analyzer.py  (NEW FILE)
---------------------------
URL and domain reputation analyzer.
Checks domain age, HTTPS, WHOIS, and known trusted sources.
Generates a 0–100 credibility score.
"""

import re
import logging
from datetime import datetime, timezone
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# ── Trusted domain lists ──────────────────────────────────────────────────────
TRUSTED_DOMAINS = {
    # International wire services
    "reuters.com", "apnews.com", "bloomberg.com", "afp.com",
    # Major broadcasters
    "bbc.com", "bbc.co.uk", "cnn.com", "nbcnews.com", "abcnews.go.com",
    "cbsnews.com", "npr.org", "pbs.org",
    # Print / digital
    "nytimes.com", "washingtonpost.com", "theguardian.com",
    "wsj.com", "economist.com", "time.com", "ft.com",
    # Indian outlets
    "thehindu.com", "indianexpress.com", "ndtv.com", "hindustantimes.com",
    "timesofindia.com", "theprint.in", "scroll.in", "wire.in",
    # Science / fact-check
    "nature.com", "science.org", "snopes.com", "factcheck.org",
    "politifact.com", "fullfact.org",
    # Government / international orgs
    "who.int", "un.org", "gov", "gov.in", "nih.gov", "cdc.gov",
}

SUSPICIOUS_PATTERNS = [
    r'\d{1,3}-\d{1,3}-\d{1,3}-\d{1,3}',  # IP-like patterns
    r'(breaking|news|truth|real|secret|exposed|insider)',
    r'\.(xyz|tk|ml|ga|cf|gq|top|click|link)$',
    r'(wordpress|blogspot|wix)\.com',
]

SUSPICIOUS_KEYWORDS = [
    "breaking", "truth", "real-news", "secret", "exposed",
    "insider", "viral", "alert", "shocking", "patriot",
]


def extract_domain(url: str) -> str:
    """Extract clean domain from a URL."""
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        # Remove www.
        if domain.startswith("www."):
            domain = domain[4:]
        return domain
    except Exception:
        return url.lower()


def check_https(url: str) -> bool:
    """Return True if the URL uses HTTPS."""
    return url.strip().startswith("https://")


def whois_lookup(domain: str) -> dict:
    """
    Perform WHOIS lookup to get domain age and registrar.
    Returns dict with creation_date, age_days, registrar.
    """
    result = {
        "creation_date": None,
        "age_days": None,
        "registrar": "Unknown",
        "error": None,
    }
    try:
        import whois
        w = whois.whois(domain)
        creation = w.creation_date
        if isinstance(creation, list):
            creation = creation[0]
        if creation:
            if creation.tzinfo is None:
                creation = creation.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            age = (now - creation).days
            result["creation_date"] = creation.strftime("%Y-%m-%d")
            result["age_days"]      = age
        result["registrar"] = getattr(w, "registrar", "Unknown") or "Unknown"
    except ImportError:
        result["error"] = "python-whois not installed"
    except Exception as e:
        result["error"] = str(e)
    return result


def compute_credibility_score(
    domain: str,
    is_https: bool,
    whois_data: dict,
    url: str = "",
) -> dict:
    """
    Compute a 0–100 credibility score based on multiple signals.

    Scoring breakdown:
      - Trusted domain list   : +50 pts
      - HTTPS                 : +15 pts
      - Domain age > 5 years  : +20 pts
      - Domain age 1-5 years  : +10 pts
      - Domain age < 1 year   : -10 pts
      - Suspicious patterns   : -20 pts each (capped at -40)
      - Suspicious keywords   : -10 pts each (capped at -30)
    """
    score    = 30  # Base score
    reasons  = []
    warnings = []

    # ── Trusted domain ────────────────────────────────────────────────────
    is_trusted = any(domain == td or domain.endswith("." + td) for td in TRUSTED_DOMAINS)
    if is_trusted:
        score += 50
        reasons.append("✅ Listed as a trusted news source (+50)")
    else:
        reasons.append("⚠️ Domain not in trusted sources list")

    # ── HTTPS ─────────────────────────────────────────────────────────────
    if is_https:
        score += 15
        reasons.append("✅ Uses secure HTTPS connection (+15)")
    else:
        score -= 10
        warnings.append("🚨 No HTTPS — insecure connection (-10)")

    # ── Domain age ────────────────────────────────────────────────────────
    age = whois_data.get("age_days")
    if age is not None:
        if age > 1825:   # 5+ years
            score += 20
            reasons.append(f"✅ Established domain — {age//365} years old (+20)")
        elif age > 365:  # 1–5 years
            score += 10
            reasons.append(f"✅ Domain age: {age//365} year(s) (+10)")
        else:
            score -= 10
            warnings.append(f"⚠️ Very new domain — only {age} days old (-10)")
    elif whois_data.get("error"):
        warnings.append(f"⚠️ WHOIS lookup failed: {whois_data['error']}")

    # ── Suspicious URL patterns ───────────────────────────────────────────
    pattern_penalty = 0
    for pattern in SUSPICIOUS_PATTERNS:
        if re.search(pattern, domain, re.IGNORECASE):
            pattern_penalty += 20
            warnings.append(f"🚨 Suspicious domain pattern detected (-20)")
            if pattern_penalty >= 40:
                break
    score -= min(pattern_penalty, 40)

    # ── Suspicious keywords ───────────────────────────────────────────────
    kw_penalty = 0
    for kw in SUSPICIOUS_KEYWORDS:
        if kw in domain:
            kw_penalty += 10
            warnings.append(f"🚨 Suspicious keyword in domain: '{kw}' (-10)")
            if kw_penalty >= 30:
                break
    score -= min(kw_penalty, 30)

    # ── Clamp ─────────────────────────────────────────────────────────────
    score = max(0, min(100, score))

    # ── Verdict ───────────────────────────────────────────────────────────
    if score >= 75:
        verdict, verdict_color = "HIGH CREDIBILITY",   "#10b981"
    elif score >= 50:
        verdict, verdict_color = "MODERATE CREDIBILITY", "#f59e0b"
    elif score >= 25:
        verdict, verdict_color = "LOW CREDIBILITY",    "#f97316"
    else:
        verdict, verdict_color = "VERY SUSPICIOUS",    "#ef4444"

    return {
        "domain":        domain,
        "score":         score,
        "verdict":       verdict,
        "verdict_color": verdict_color,
        "is_trusted":    is_trusted,
        "is_https":      is_https,
        "whois":         whois_data,
        "reasons":       reasons,
        "warnings":      warnings,
    }


def analyze_url(url: str) -> dict:
    """
    Full URL analysis pipeline.

    Args:
        url: Any URL string (with or without https://)

    Returns:
        Complete analysis dict including credibility score
    """
    if not url or not url.strip():
        raise ValueError("URL cannot be empty.")

    url = url.strip()
    domain    = extract_domain(url)
    is_https  = check_https(url)
    whois_data = whois_lookup(domain)
    result    = compute_credibility_score(domain, is_https, whois_data, url)

    logger.info(f"URL analysis complete: {domain} → Score {result['score']}/100")
    return result