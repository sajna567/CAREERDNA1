"""
Verification helpers for the AI Placement Predictor.

GitHub: fully automated, using GitHub's public REST API (no auth needed
for public repos, though rate limits are lower without a token).

LinkedIn: NOT scraped. LinkedIn has no public API for reading a user's
posts/certificates, and scraping it violates their terms of service.
Instead we just store the submitted link and mark it for manual TPO
review -- this still creates an audit trail even without automation.

Certificate/credential links: generic, provider-agnostic checker.
Confirms the link is live, and (optionally) does a tolerant word-level
name match against the page's visible text. Falls back to "Needs Manual
Review" for anything ambiguous -- including a heuristic flag for pages
that appear to be JavaScript-rendered (where requests.get() can't see
the real content at all).
"""

import os
import re
import datetime
import requests

GITHUB_API = "https://api.github.com/repos"

# Optional: set a GitHub personal access token as an environment variable
# (GITHUB_TOKEN) to raise the rate limit from 60/hour to 5,000/hour.
# Not required for local testing, but recommended before a live demo.
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")


def _github_headers():
    if GITHUB_TOKEN:
        return {"Authorization": f"Bearer {GITHUB_TOKEN}"}
    return {}


def parse_github_url(url: str):
    """Extracts (owner, repo) from a GitHub URL. Returns None if invalid."""
    match = re.search(r"github\.com/([^/]+)/([^/?#]+)", url.strip())
    if not match:
        return None
    owner, repo = match.group(1), match.group(2)
    if repo.endswith(".git"):
        repo = repo[: -len(".git")]
    return owner, repo


def get_repo_quality(github_url: str) -> dict:
    """
    Fetches real repo data from GitHub's public API and computes a
    0-100 project quality score from stars, activity recency, README
    presence, and language diversity.
    Returns a dict with the raw metrics and the final score, or an
    'error' key if the repo couldn't be reached.
    """
    parsed = parse_github_url(github_url)
    if not parsed:
        return {"error": "Could not parse a valid GitHub repo URL."}

    owner, repo = parsed
    repo_endpoint = f"{GITHUB_API}/{owner}/{repo}"
    headers = _github_headers()

    try:
        resp = requests.get(repo_endpoint, headers=headers, timeout=10)
    except requests.exceptions.ConnectTimeout:
        return {"error": "Could not reach GitHub — check your network connection."}
    except requests.exceptions.RequestException as e:
        return {"error": f"GitHub check failed: {e}"}

    if resp.status_code != 200:
        return {"error": f"GitHub API returned {resp.status_code} for {owner}/{repo}"}

    data = resp.json()

    # Check for a README
    try:
        readme_resp = requests.get(f"{repo_endpoint}/readme", headers=headers, timeout=10)
        has_readme = readme_resp.status_code == 200
    except requests.exceptions.RequestException:
        has_readme = False

    # Get language breakdown
    try:
        lang_resp = requests.get(f"{repo_endpoint}/languages", headers=headers, timeout=10)
        languages = list(lang_resp.json().keys()) if lang_resp.status_code == 200 else []
    except requests.exceptions.RequestException:
        languages = []

    stars = data.get("stargazers_count", 0)
    forks = data.get("forks_count", 0)
    pushed_at = data.get("pushed_at", "")

    is_recent = False
    if pushed_at:
        last_push = datetime.datetime.strptime(pushed_at, "%Y-%m-%dT%H:%M:%SZ")
        is_recent = (datetime.datetime.utcnow() - last_push).days <= 180

    # --- Score components (out of 100) ---
    star_score = min(stars, 20) * 1          # up to 20 pts
    fork_score = min(forks, 10) * 1          # up to 10 pts
    readme_score = 20 if has_readme else 0   # 20 pts
    recency_score = 20 if is_recent else 0   # 20 pts
    language_score = min(len(languages), 3) * 10  # up to 30 pts

    total_score = star_score + fork_score + readme_score + recency_score + language_score

    return {
        "repo": f"{owner}/{repo}",
        "stars": stars,
        "forks": forks,
        "has_readme": has_readme,
        "recently_active": is_recent,
        "languages": languages,
        "quality_score": min(total_score, 100),
    }


def verify_credential_link(url: str, student_name: str = "") -> dict:
    """
    Generic verifier for certificate/internship proof links (Coursera
    verify pages, NPTEL verification, AWS/Microsoft certification
    verification, Credly badges, offer letter links, etc).

    Works across any provider because it doesn't parse provider-specific
    page structure -- it just confirms the link is genuinely live, and
    optionally checks whether the student's name appears on the page as
    a lightweight authenticity signal. Anything ambiguous is flagged for
    manual TPO review rather than silently accepted or silently rejected.
    """
    url = url.strip()
    if not url:
        return {"verification_status": "No link submitted"}

    if not url.lower().startswith(("http://", "https://")):
        return {
            "verification_status": "Needs Manual Review",
            "reason": "This looks like an ID/roll number, not a link. Please paste the verification URL (e.g. from the certificate's QR code)."
        }

    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10, allow_redirects=True)
    except requests.RequestException as e:
        return {"verification_status": "Needs Manual Review", "reason": f"Link unreachable ({e.__class__.__name__})"}

    if resp.status_code != 200:
        return {"verification_status": "Needs Manual Review", "reason": f"Link returned status {resp.status_code}"}

    raw_html = resp.text

    # Strip HTML tags so name parts split across elements can still match,
    # then collapse whitespace/newlines into single spaces.
    visible_text = re.sub(r"<[^>]+>", " ", raw_html)
    visible_text = re.sub(r"\s+", " ", visible_text).strip().lower()

    # Heuristic: if very little visible text came through relative to the
    # raw HTML size, the page is likely JS-rendered and the real content
    # (including the name) never reached us via a plain GET request.
    likely_js_rendered = len(visible_text) < 200 and len(raw_html) > 2000

    if student_name:
        name_parts = [p for p in student_name.strip().lower().split() if len(p) > 1]
        matches = sum(1 for part in name_parts if part in visible_text)
        # Require all but at most one word to match (tolerates a missing
        # middle initial or minor formatting difference).
        name_match = len(name_parts) > 0 and matches >= max(1, len(name_parts) - 1)

        if name_match:
            return {"verification_status": "Auto-Verified", "reason": "Link is live and student name found on page"}
        elif likely_js_rendered:
            return {
                "verification_status": "Needs Manual Review",
                "reason": "Page content appears to load via JavaScript — name could not be checked automatically"
            }
        else:
            return {"verification_status": "Needs Manual Review", "reason": "Link is live but student name not found on page"}

    return {"verification_status": "Link Live (name not checked)", "reason": "Provide your name to enable full auto-verification"}


if __name__ == "__main__":
    # Demo against a real public repo
    result = get_repo_quality("https://github.com/streamlit/streamlit")
    print("GitHub repo quality demo:")
    for k, v in result.items():
        print(f"  {k}: {v}")

    print("\nCredential link verification demo:")
    proof = verify_credential_link("https://github.com/streamlit/streamlit", student_name="")
    for k, v in proof.items():
        print(f"  {k}: {v}")