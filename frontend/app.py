import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st

import os


def _setting(name, default=""):
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:
        return default


API_URL = _setting("COGNISAFE_API_URL", "http://127.0.0.1:8000").rstrip("/")

VERDICT_COLORS = {
    "SAFE": "#22c55e",
    "SUSPICIOUS": "#eab308",
    "MALICIOUS": "#ef4444",
    "UNVERIFIED": "#9ca3af",
}

PAGES = [
    "Home Dashboard",
    "URL Scanner",
    "Email and Message Scanner",
    "QR Shield",
    "Scan History",
    "Threat Intelligence Status",
    "ML Model Performance",
    "About COGNISAFE",
]

st.set_page_config(page_title="COGNISAFE", page_icon="🛡️", layout="wide")


def backend_is_running():
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        return response.status_code == 200
    except requests.RequestException:
        return False


def call_api(path, payload):
    """Send a POST request to the backend. Returns (result, error_message)."""
    try:
        response = requests.post(f"{API_URL}{path}", json=payload, timeout=30)
    except requests.RequestException as error:
        return None, f"Could not reach the backend: {error}"
    if response.status_code != 200:
        return None, f"Backend returned status {response.status_code}: {response.text}"
    try:
        return response.json(), None
    except ValueError:
        return None, "Backend reply was not valid JSON."


def show_verdict(result):
    """Big colored verdict box, then reasons, then technical details."""
    verdict = str(result.get("verdict", "UNVERIFIED")).upper()
    color = VERDICT_COLORS.get(verdict, VERDICT_COLORS["UNVERIFIED"])
    score = result.get("risk_score")
    score_text = f"Risk score: {score}/100" if score is not None else "Risk score: not available"

    st.markdown(
        f"""
        <div style="background-color:{color}22; border:3px solid {color};
                    border-radius:14px; padding:24px; text-align:center; margin:12px 0;">
            <div style="font-size:48px; font-weight:800; color:{color};">{verdict}</div>
            <div style="font-size:18px; color:#e6edf7;">{score_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    action = result.get("recommended_action")
    if action:
        st.markdown(f"**What to do:** {action}")

    reasons = result.get("reasons") or []
    if reasons:
        st.markdown("**Why:**")
        for reason in reasons:
            st.write(f"- {reason}")

    with st.expander("Technical details"):
        st.json(result)


 
def get_health():
    """Fetch the backend health reply. Returns (dict_or_None)."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        if response.status_code == 200:
            return response.json()
    except (requests.RequestException, ValueError):
        pass
    return None



def show_home():
    st.title("🛡️ COGNISAFE")
    st.caption("Detect. Analyse. Prevent. Protect.")

    health = get_health()
    if health is None:
        st.error("Backend API: not reachable. Start it with uvicorn in the backend folder.")
        return
    st.success("Backend API: running")

    records, error = get_history()
    if error:
        st.error(error)
        return

    table = pd.DataFrame(records or [])
    if "verdict" in table.columns:
        verdicts = table["verdict"].astype(str).str.upper()
    else:
        verdicts = pd.Series([], dtype=str)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total scans", len(table))
    col2.metric("🔴 Malicious", int((verdicts == "MALICIOUS").sum()))
    col3.metric("🟡 Suspicious", int((verdicts == "SUSPICIOUS").sum()))
    col4.metric("🟢 Safe", int((verdicts == "SAFE").sum()))
    col5.metric("⚪ Unverified", int((verdicts == "UNVERIFIED").sum()))

    st.subheader("Recent scan activity")
    if table.empty:
        st.info("No scans yet. Run a scan from the URL or Message page.")
    else:
        st.dataframe(table.head(5), use_container_width=True)

    with st.expander("Backend health details"):
        st.json(health)


def show_url_scanner():
    st.title("🔗 URL Scanner")
    st.caption("Paste a link to check it. COGNISAFE does not open the link for you.")
    url = st.text_input("Link to check", placeholder="https://example.com/login")

    if st.button("Scan URL", type="primary"):
        if not url.strip():
            st.warning("Please paste a link first.")
            return
        with st.spinner("Scanning..."):
            result, error = call_api("/api/scan/url", {"url": url.strip()})
        if error:
            st.error(error)
        else:
            show_verdict(result)

def show_text_scanner():
    st.title("✉️ Email and Message Scanner")
    st.caption("Paste an email, SMS or chat message. It is checked, not stored in full.")
    text = st.text_area("Message to check", height=220, placeholder="Paste the message here...")

    if st.button("Scan message", type="primary"):
        if not text.strip():
            st.warning("Please paste a message first.")
            return
        with st.spinner("Scanning..."):
            result, error = call_api("/api/scan/text", {"text": text.strip()})
        if error:
            st.error(error)
        else:
            show_verdict(result)

def get_history():
    """Fetch scan history. Returns (list_of_records, error_message)."""
    try:
        response = requests.get(f"{API_URL}/api/history", timeout=10)
    except requests.RequestException as error:
        return None, f"Could not reach the backend: {error}"
    if response.status_code != 200:
        return None, f"Backend returned status {response.status_code}: {response.text}"
    try:
        data = response.json()
    except ValueError:
        return None, "Backend reply was not valid JSON."

    if isinstance(data, list):
        return data, None
    if isinstance(data, dict):
        for key in ("items", "history", "scans", "results", "data"):
            if isinstance(data.get(key), list):
                return data[key], None
    return None, f"Unexpected history format: {str(data)[:300]}"


def show_history():
    st.title("🕘 Scan History")
    records, error = get_history()
    if error:
        st.error(error)
        return
    if not records:
        st.info("No scans yet. Run a scan from the URL or Message page first.")
        return

    table = pd.DataFrame(records)

    if "verdict" in table.columns:
        options = ["ALL", "SAFE", "SUSPICIOUS", "MALICIOUS", "UNVERIFIED"]
        chosen = st.selectbox("Filter by verdict", options)
        if chosen != "ALL":
            table = table[table["verdict"].astype(str).str.upper() == chosen]

    st.caption(f"Showing {len(table)} scan(s)")
    st.dataframe(table, use_container_width=True)


def find_intel_entries(data):
    """Search a reply for entries that have both a 'source' and a 'status'."""
    found = []
    if isinstance(data, dict):
        if "source" in data and "status" in data:
            found.append(data)
        for value in data.values():
            found.extend(find_intel_entries(value))
    elif isinstance(data, list):
        for item in data:
            found.extend(find_intel_entries(item))
    return found


def show_threat_intel():
    st.title("🌐 Threat Intelligence Status")
    st.caption("External services that can confirm whether a link is known to be dangerous.")
    st.info(
        "Only the web address is sent to these services, without anything after a "
        "'?' or '#'. Message text is never sent. A link that is not listed is "
        "never treated as proof that it is safe."
    )

    st.markdown("**Service notes**")
    st.markdown(
        "- **Google Safe Browsing**: needs `GOOGLE_SAFE_BROWSING_API_KEY` in `.env`\n"
        "- **URLhaus**: needs a free abuse.ch key (`URLHAUS_AUTH_KEY`)\n"
        "- **PhishTank**: needs `PHISHTANK_API_KEY`. PhishTank has closed new registrations, "
        "so a new key may not be available."
    )

    st.subheader("Live check")
    st.caption("Scans Google's official test link. The link is never opened, only looked up.")
    if st.button("Run test check", type="primary"):
        test_url = "http://testsafebrowsing.appspot.com/s/malware.html"
        with st.spinner("Asking the services..."):
            result, error = call_api("/api/scan/url", {"url": test_url})
        if error:
            st.error(error)
            return

        entries = find_intel_entries(result)
        if entries:
            rows = [
                {
                    "Service": entry.get("source"),
                    "Status": entry.get("status"),
                    "Listed as malicious": entry.get("listed_malicious"),
                    "Detail": entry.get("detail"),
                }
                for entry in entries
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.warning("The reply did not contain per-service results in the format I expected. Raw reply below.")

        with st.expander("Technical details"):
            st.json(result)


def show_about():
    st.title("ℹ️ About COGNISAFE")
    st.caption("Detect. Analyse. Prevent. Protect.")
    st.markdown(
        """
COGNISAFE is a college project that helps people tell whether a link or
message is dangerous.

**How it decides** — three layers of evidence are combined:
1. Machine-learning models (one for URLs, one for messages)
2. Rule-based security checks
3. External threat intelligence (added in Phase 10)

**The four verdicts**
- 🟢 **SAFE**: there is positive evidence it is legitimate
- 🟡 **SUSPICIOUS**: warning signs were found
- 🔴 **MALICIOUS**: strong evidence it is dangerous
- ⚪ **UNVERIFIED**: not enough evidence either way

**Please remember**
- A risk score is not a calibrated probability.
- No detector is perfect. Scams can be missed, and safe things can be flagged.
- COGNISAFE never opens links for you.
- Browser blocking, Gmail integration and Android protection are future
  ideas and do not exist yet.
        """
    )
def read_metrics(filename):
    path = Path(__file__).resolve().parent.parent / "models" / filename
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def show_number(column, label, value, percent=True):
    if isinstance(value, (int, float)):
        column.metric(label, f"{value * 100:.2f}%" if percent else f"{value:.4f}")
    else:
        column.metric(label, "n/a")


def show_matrix(matrix, labels):
    if isinstance(matrix, list) and matrix and isinstance(matrix[0], list):
        names_rows = [f"Actual: {name}" for name in labels]
        names_cols = [f"Predicted: {name}" for name in labels]
        if len(matrix) == len(labels) and len(matrix[0]) == len(labels):
            st.dataframe(pd.DataFrame(matrix, index=names_rows, columns=names_cols), use_container_width=True)
            return
    st.json(matrix)


def show_model_performance():
    st.title("📊 ML Model Performance")
    st.caption("Only real measured results are shown here. Nothing is invented.")

    models_dir = Path(__file__).resolve().parent.parent / "models"
    if not models_dir.exists():
        st.error(f"Models folder not found: {models_dir}")
        return

    model_files = sorted(models_dir.glob("*.joblib"))
    if model_files:
        names = ", ".join(f.name for f in model_files)
        st.success(f"Trained model files found: {names}")
    else:
        st.warning("No trained model files found. ML detection is unavailable until training is run.")

    st.warning(
        "These scores come from a test set drawn from the same collection as the training data, "
        "so real-world performance can be lower. Scores are not calibrated probabilities."
    )

    # ---------- URL model ----------
    st.header("URL phishing model")
    url_data = read_metrics("url_model_metrics.json")
    if not url_data:
        st.info("No url_model_metrics.json found, so there are no measured numbers to show.")
    else:
        chosen = url_data.get("selected_model", {})
        test = chosen.get("test_metrics", {})
        st.markdown(f"**Chosen algorithm:** {chosen.get('name', 'unknown')}  \n"
                    f"**Chosen by:** {chosen.get('selection_rule', 'unknown')}  \n"
                    f"**Test rows:** {test.get('n', 'n/a')}")
        row1 = st.columns(4)
        show_number(row1[0], "Accuracy", test.get("accuracy"))
        show_number(row1[1], "Precision", test.get("precision"))
        show_number(row1[2], "Recall", test.get("recall"))
        show_number(row1[3], "F1", test.get("f1"))
        row2 = st.columns(3)
        show_number(row2[0], "False-positive rate", test.get("false_positive_rate"))
        show_number(row2[1], "False-negative rate", test.get("false_negative_rate"))
        show_number(row2[2], "ROC-AUC", test.get("roc_auc"), percent=False)
        st.markdown("**Confusion matrix** (phishing is the positive class)")
        show_matrix(test.get("confusion_matrix"), ["legitimate", "phishing"])
        for note in url_data.get("notes", []):
            st.caption("• " + str(note))
        with st.expander("All saved details for the URL model"):
            st.json(url_data)

    # ---------- Text model ----------
    st.header("Message scam model")
    text_data = read_metrics("text_model_metrics.json")
    if not text_data:
        st.info("No text_model_metrics.json found, so there are no measured numbers to show.")
    else:
        chosen = text_data.get("selected_model", {})
        test = chosen.get("test_metrics", {})
        classes = test.get("classes") or text_data.get("classes") or []
        st.markdown(f"**Chosen algorithm:** {chosen.get('name', 'unknown')}  \n"
                    f"**Chosen by:** {chosen.get('selection_rule', 'unknown')}  \n"
                    f"**Training data:** {', '.join(text_data.get('sources', []))}  \n"
                    f"**Test rows:** {test.get('n', 'n/a')}")
        row1 = st.columns(4)
        show_number(row1[0], "Accuracy", test.get("accuracy"))
        show_number(row1[1], "Macro precision", test.get("macro_precision"))
        show_number(row1[2], "Macro recall", test.get("macro_recall"))
        show_number(row1[3], "Macro F1", test.get("macro_f1"))
        baseline = chosen.get("majority_class_accuracy_on_test")
        if isinstance(baseline, (int, float)):
            st.caption(
                f"For comparison, always guessing the most common class would score "
                f"{baseline * 100:.2f}% accuracy, so accuracy alone can look better than it is."
            )
        st.markdown("**Confusion matrix**")
        show_matrix(test.get("confusion_matrix"), classes)
        if test.get("per_class"):
            st.markdown("**Scores for each class**")
            per_class = test["per_class"]
            try:
                st.dataframe(pd.DataFrame(per_class).T if isinstance(per_class, dict) else pd.DataFrame(per_class),
                             use_container_width=True)
            except ValueError:
                st.json(per_class)
        if test.get("scam_vs_legitimate"):
            st.markdown("**Scam vs legitimate**")
            st.json(test["scam_vs_legitimate"])
        for note in text_data.get("notes", []):
            st.caption("• " + str(note))
        with st.expander("All saved details for the message model"):
            st.json(text_data)

def show_qr_shield():
    st.title("📷 QR Shield")
    st.caption("Upload a photo or screenshot of a QR code. COGNISAFE checks the link before you open it.")
    uploaded = st.file_uploader("QR code image", type=["png", "jpg", "jpeg"])
    if uploaded is None:
        return

    image_bytes = uploaded.getvalue()
    if len(image_bytes) > 5 * 1024 * 1024:
        st.error("That image is too large. Please use one under 5 MB.")
        return

    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("This file could not be read as an image.")
        return
    st.image(uploaded, width=250)

    decoded_text, _, _ = cv2.QRCodeDetector().detectAndDecode(image)
    if not decoded_text:
        st.warning("No readable QR code was found. Try a clearer, closer image.")
        return

    st.markdown("**The QR code contains:**")
    st.code(decoded_text, language=None)

    if not decoded_text.lower().startswith(("http://", "https://")):
        st.info("This QR code does not contain a web link, so COGNISAFE did not scan it. Treat unknown content with care.")
        return

    with st.spinner("Scanning the link inside the QR code..."):
        result, error = call_api("/api/scan/url", {"url": decoded_text.strip()})
    if error:
        st.error(error)
    else:
        st.markdown("**Check this verdict before you open the link:**")
        show_verdict(result)

def show_placeholder(name):
    st.title(name)
    st.info("This page will be built in the next steps of Phase 7.")


st.sidebar.title("COGNISAFE")
page = st.sidebar.radio("Go to", PAGES)

if page == "Home Dashboard":
    show_home()
elif page == "URL Scanner":
    show_url_scanner()
elif page == "Email and Message Scanner":
    show_text_scanner()
elif page == "Scan History":
    show_history()
elif page == "Threat Intelligence Status":
    show_threat_intel()
elif page == "About COGNISAFE":
    show_about()
elif page == "ML Model Performance":
    show_model_performance()
elif page == "QR Shield":
    show_qr_shield()
else:
    show_placeholder(page)