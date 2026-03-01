import io
import streamlit as st
import pandas as pd
import plotly.express as px
import json
import os
import math
from groq import Groq
from dotenv import load_dotenv
from gamification import normalize_transactions, compute_gamification

load_dotenv(override=True)

# -------------------------------------------------
# PAGE SETUP
# -------------------------------------------------
st.set_page_config(
    page_title="Finance Manager Pro",
    page_icon="💰",
    layout="wide"
)

# -------------------------------------------------
# SIDEBAR NAVIGATION
# -------------------------------------------------
st.markdown("""
<style>
[data-testid="stSidebar"] {
    min-width: 230px !important;
    width: 230px !important;
}
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    text-align: left;
    background: transparent;
    border: none;
    padding: 8px 14px;
    border-radius: 6px;
    font-size: 0.95rem;
    color: inherit;
    margin-bottom: 2px;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255, 255, 255, 0.08);
}
</style>
""", unsafe_allow_html=True)

_NAV_PAGES = [
    ("📊 Dashboard",       "Dashboard"),
    ("🤖 AI Coach",        "AI Coach"),
    ("🛡️ Services Guide",  "Financial Services Guide"),
    ("🏆 Gamification",    "Gamification"),
]

if "page" not in st.session_state:
    st.session_state["page"] = "Dashboard"

with st.sidebar:
    st.markdown("### 💰 Finance Manager Pro")
    st.caption("Financial Resilience Platform")
    st.markdown("---")
    for _label, _key in _NAV_PAGES:
        if st.session_state["page"] == _key:
            st.markdown(
                f'<div style="background:rgba(255,255,255,0.10);border-radius:6px;'
                f'padding:8px 14px;font-weight:700;margin-bottom:4px;">{_label}</div>',
                unsafe_allow_html=True,
            )
        else:
            if st.button(_label, key=f"nav_{_key}", use_container_width=True):
                st.session_state["page"] = _key
                st.rerun()

page = st.session_state["page"]


# -------------------------------------------------
# SHARED FILE HELPERS (CSV + PDF)
# -------------------------------------------------

def _clean_numeric(series: pd.Series) -> pd.Series:
    """Strip £, commas, and whitespace then coerce to float."""
    return pd.to_numeric(
        series.astype(str).str.replace(r"[£,\s]", "", regex=True),
        errors="coerce",
    )


def _standardise_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Core column-detection logic shared by both CSV and PDF paths.
    Returns a DataFrame with exactly: Date, AmountSigned, Label.
    Raises ValueError if required columns cannot be detected.
    """
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    cols_lower = {c.lower(): c for c in df.columns}
    found = list(df.columns)

    # --- Date ---
    date_col = next(
        (cols_lower[k] for k in ["date", "transaction date", "trans date"] if k in cols_lower),
        None,
    )
    if not date_col:
        raise ValueError(f"Could not find a Date column. Columns found: {found}")
    df["Date"] = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])

    # --- Amount ---
    moneyin_col  = next((cols_lower[k] for k in ["moneyin", "money in", "credit", "credits", "paid in"] if k in cols_lower), None)
    moneyout_col = next((cols_lower[k] for k in ["moneyout", "money out", "debit", "debits", "paid out"] if k in cols_lower), None)
    amount_col   = next((cols_lower[k] for k in ["amount", "value", "total"] if k in cols_lower), None)
    type_col     = next((cols_lower[k] for k in ["debit/credit", "type", "transaction type"] if k in cols_lower), None)

    if moneyin_col and moneyout_col:
        money_in  = _clean_numeric(df[moneyin_col]).fillna(0)
        money_out = _clean_numeric(df[moneyout_col]).fillna(0)
        df["AmountSigned"] = money_in - money_out
    elif amount_col and type_col:
        amt   = _clean_numeric(df[amount_col]).fillna(0)
        types = df[type_col].astype(str).str.lower().str.strip()
        df["AmountSigned"] = amt.where(types == "credit", -amt)
    elif amount_col:
        df["AmountSigned"] = _clean_numeric(df[amount_col]).fillna(0)
    else:
        raise ValueError(f"Could not detect amount columns. Columns found: {found}")

    # --- Label ---
    cat_col  = next((cols_lower[k] for k in ["category", "categories"] if k in cols_lower), None)
    desc_col = next((cols_lower[k] for k in ["description", "desc", "details", "narrative", "reference", "memo"] if k in cols_lower), None)
    label_col = cat_col or desc_col
    if label_col:
        df["Label"] = df[label_col].astype(str)
    else:
        df["Label"] = "Uncategorised"

    return df[["Date", "AmountSigned", "Label"]].reset_index(drop=True)


def _extract_pdf_text_from_bytes(pdf_bytes: bytes) -> str:
    """Extract raw text from PDF bytes using pdfplumber."""
    try:
        import pdfplumber
    except ImportError:
        raise ValueError("pdfplumber is not installed. Run: pip install pdfplumber")
    text_parts = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
    return "\n".join(text_parts)


def _groq_parse_pdf_transactions(raw_text: str) -> pd.DataFrame:
    """Use Groq LLM to extract transactions from raw PDF text."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set. Cannot use AI PDF parsing.")
    groq_client = Groq(api_key=api_key)
    prompt = (
        "Extract all bank transactions from the text below. "
        "Return ONLY a valid JSON array — no markdown, no explanation. "
        "Each item must have exactly three fields:\n"
        '  "date": string (ISO format preferred, e.g. "2024-01-15"),\n'
        '  "description": string,\n'
        '  "amount": number (negative = expense/debit, positive = income/credit).\n'
        "If no transactions are found, return [].\n\n"
        f"Text:\n{raw_text[:8000]}"
    )
    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    content = resp.choices[0].message.content.strip()
    transactions = json.loads(content)
    if not isinstance(transactions, list) or len(transactions) == 0:
        raise ValueError("No transactions could be extracted from the PDF.")
    df = pd.DataFrame(transactions)
    for field in ("date", "description", "amount"):
        if field not in df.columns:
            raise ValueError(f"AI response missing required field: '{field}'")
    df["Date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    if df.empty:
        raise ValueError("No valid dates found in the extracted transactions.")
    df["AmountSigned"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["Label"] = df["description"].astype(str)
    return df[["Date", "AmountSigned", "Label"]].reset_index(drop=True)


def standardise_transactions_csv(uploaded_file) -> pd.DataFrame:
    """Read a CSV and standardise to (Date, AmountSigned, Label)."""
    return _standardise_df(pd.read_csv(uploaded_file))


# -------------------------------------------------
# DASHBOARD HELPERS
# -------------------------------------------------
_CATEGORY_RULES = [
    (["tesco", "aldi", "sainsbury", "lidl", "asda", "morrisons", "waitrose", "co-op", "coop"], "Groceries"),
    (["rent", "mortgage", "bill", "council", "water", "electric", "gas", "utility", "broadband", "insurance"], "Bills"),
    (["uber", "train", "tfl", "bus", "rail", "national rail", "oyster", "taxi", "lyft", "fuel", "petrol"], "Transport"),
    (["uniqlo", "amazon", "zara", "asos", "primark", "h&m", "nike", "adidas", "ebay", "etsy", "shein"], "Shopping"),
    (["restaurant", "cafe", "coffee", "starbucks", "mcdonalds", "kfc", "nandos", "deliveroo", "just eat", "uber eats", "pizza"], "Eating Out"),
]

def auto_categorise(label: str) -> str:
    lower = label.lower()
    for keywords, category in _CATEGORY_RULES:
        if any(kw in lower for kw in keywords):
            return category
    return label


def compute_health_score(income: float, expenses: float, savings: float) -> tuple[int, str]:
    if income > 0:
        savings_rate = (income - expenses) / income
        savings_rate = max(0.0, min(savings_rate, 0.5))
        savings_score = savings_rate * 100
    else:
        savings_score = 0.0

    emergency_months = savings / max(expenses, 1)
    emergency_score = min(emergency_months * 10, 50)

    total_score = min(int(savings_score + emergency_score), 100)

    if total_score >= 80:
        label = "Strong"
    elif total_score >= 60:
        label = "Stable"
    elif total_score >= 40:
        label = "Improving"
    else:
        label = "Vulnerable"

    return total_score, label


def detect_recurring_bills(debits_df) -> pd.DataFrame:
    if debits_df.empty:
        return pd.DataFrame()

    df = debits_df.copy()
    df["Month"] = df["Date"].dt.to_period("M")
    results = []

    for label, group in df.groupby("Category"):
        if label in ("", "Uncategorised"):
            continue
        months = group["Month"].unique()
        if len(months) < 2:
            continue
        avg_amount = group["Amount"].mean()
        # Check amounts are within £2 of the average (consistent charge)
        close_enough = (group["Amount"] - avg_amount).abs() <= 2.0
        if close_enough.sum() >= 2:
            results.append({
                "Bill": label,
                "Avg Amount": round(avg_amount, 2),
                "Frequency": "Monthly",
                "Months Seen": len(months),
            })

    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).sort_values("Avg Amount", ascending=False)


def monthly_comparison(debits_df):
    """Returns (this_month_spend, last_month_spend, diff, has_data)."""
    if debits_df.empty:
        return 0, 0, 0, False

    df = debits_df.copy()
    df["Month"] = df["Date"].dt.to_period("M")
    monthly = df.groupby("Month")["Amount"].sum().sort_index()

    if len(monthly) < 2:
        return monthly.iloc[-1] if len(monthly) == 1 else 0, 0, 0, False

    this_m  = float(monthly.iloc[-1])
    last_m  = float(monthly.iloc[-2])
    diff    = this_m - last_m
    return this_m, last_m, diff, True


# =================================================
# ================= DASHBOARD =====================
# =================================================
if page == "Dashboard":

    st.title("Finance Manager Pro")

    uploaded_file = st.file_uploader("Upload transaction CSV or PDF", type=["csv", "pdf"])

    if uploaded_file:
        if uploaded_file.name.lower().endswith(".pdf"):
            _pdf_key   = f"pdf_bytes_{uploaded_file.name}_{uploaded_file.size}"
            _parse_key = f"pdf_parsed_{uploaded_file.name}_{uploaded_file.size}"
            if _pdf_key not in st.session_state:
                st.session_state[_pdf_key] = uploaded_file.read()
            _pdf_bytes = st.session_state[_pdf_key]
            try:
                _raw_text = _extract_pdf_text_from_bytes(_pdf_bytes)
            except ValueError as e:
                st.error(str(e))
                st.stop()
            if len(_raw_text.strip()) < 100:
                st.error(
                    "This PDF looks like a scanned image — text cannot be extracted from it. "
                    "Please export your bank statement as a CSV from your bank's website instead."
                )
                st.stop()
            _use_ai = st.checkbox("Use AI PDF parsing (beta)", key="dash_pdf_ai")
            if not _use_ai:
                st.info(
                    "Tick the checkbox above to extract transactions with AI, "
                    "or export your statement as CSV for the most reliable results."
                )
            elif _parse_key not in st.session_state:
                with st.spinner("Analysing your PDF with AI — this may take a moment..."):
                    try:
                        _std = _groq_parse_pdf_transactions(_raw_text)
                        st.session_state["tx_std"] = _std
                        st.session_state[_parse_key] = True
                        st.success(f"Extracted {len(_std)} transactions from your PDF.")
                    except json.JSONDecodeError:
                        st.error(
                            "The AI could not return usable data from your PDF. "
                            "For best results, export your statement as CSV from your bank."
                        )
                        st.stop()
                    except ValueError as e:
                        st.error(f"{e} Try exporting your statement as CSV.")
                        st.stop()
            else:
                st.success(f"PDF loaded — {len(st.session_state.get('tx_std', pd.DataFrame()))} transactions ready.")
        else:
            try:
                std = standardise_transactions_csv(uploaded_file)
                st.session_state["tx_std"] = std
            except ValueError as e:
                st.error(str(e))
                st.stop()

    if "tx_std" in st.session_state:
        if st.button("Clear uploaded file"):
            del st.session_state["tx_std"]
            st.rerun()

        std = st.session_state["tx_std"]
        _ref_ts = std["Date"].max().normalize()  # anchor all date logic to latest transaction

        debits_df  = std[std["AmountSigned"] < 0].copy()
        debits_df["Amount"]   = debits_df["AmountSigned"].abs()
        debits_df["Category"] = debits_df["Label"].apply(auto_categorise)

        credits_df  = std[std["AmountSigned"] > 0].copy()
        credits_df["Amount"]   = credits_df["AmountSigned"]
        credits_df["Category"] = credits_df["Label"].apply(auto_categorise)

        total_spent  = debits_df["Amount"].sum()
        total_income = credits_df["Amount"].sum()
        net          = total_income - total_spent
        totals       = debits_df.groupby("Category")["Amount"].sum().reset_index().sort_values("Amount", ascending=False)
        top5         = debits_df.nlargest(5, "Amount")[["Date", "Category", "Amount"]].copy()
        trend        = debits_df.groupby(debits_df["Date"].dt.date)["Amount"].sum().reset_index()
        trend.columns = ["Date", "Amount"]

        # ----- FINANCIAL SNAPSHOT HERO -----
        st.subheader("📊 Financial Snapshot")
        score, score_label = compute_health_score(total_income, total_spent, net)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Income",  f"£{total_income:,.2f}")
        c2.metric("Total Spent",   f"£{total_spent:,.2f}")
        c3.metric("Net Balance",   f"£{net:,.2f}", delta=f"£{net:,.2f}")
        c4.metric("Health Score",  f"{score} / 100", delta=score_label)

        st.progress(score / 100)
        st.markdown("<br>", unsafe_allow_html=True)

        if net < 0:
            st.error("🔴 At Risk — you are spending more than you earn.")
        elif total_spent > total_income:
            st.warning("🟡 Vulnerable — spending is higher than income.")
        else:
            st.success("🟢 Stable — you're on track this month.")

        st.markdown("---")

        # ----- STAY ON TRACK TODAY -----
        st.subheader("🎯 Stay On Track Today")

        # Anchor to the latest transaction date in the file (not system clock)
        _ref_month         = _ref_ts.to_period("M")
        _sot_month         = std[std["Date"].dt.to_period("M") == _ref_month]
        _income_this_month = float(_sot_month[_sot_month["AmountSigned"] > 0]["AmountSigned"].sum())
        _spent_this_month  = float(_sot_month[_sot_month["AmountSigned"] < 0]["AmountSigned"].abs().sum())
        _today_spend       = float(
            _sot_month[
                (_sot_month["AmountSigned"] < 0) &
                (_sot_month["Date"].dt.normalize() == _ref_ts)
            ]["AmountSigned"].abs().sum()
        )

        _days_in_month  = _ref_month.days_in_month
        _days_elapsed   = int(_sot_month["Date"].dt.normalize().nunique())
        _days_remaining = max(_days_in_month - _days_elapsed, 1)

        if _income_this_month > 0:
            _daily_limit = (_income_this_month - _spent_this_month) / _days_remaining
        else:
            # Fallback: average daily spend of the reference month
            _daily_limit = _spent_this_month / max(_days_elapsed, 1)

        # Status thresholds
        if _today_spend <= _daily_limit:
            _track_status, _track_fn = "🟢 On Track", st.success
        elif _today_spend <= _daily_limit * 1.25:
            _track_status, _track_fn = "🟡 Caution", st.warning
        else:
            _track_status, _track_fn = "🔴 Risk", st.error

        if _income_this_month > 0 or _spent_this_month > 0:
            if _daily_limit > 0:
                st.success(f"### £{_daily_limit:,.2f} per day")
            else:
                st.error(f"### £{_daily_limit:,.2f} per day")

            st.progress(float(min(_today_spend / max(_daily_limit, 0.01), 1.0)))
            st.caption(
                f"Today's spend: **£{_today_spend:,.2f}** · "
                f"Daily limit: **£{_daily_limit:,.2f}** · "
                f"{_days_remaining} day{'s' if _days_remaining != 1 else ''} remaining in month"
            )
            _track_fn(_track_status)
        else:
            st.info("No transactions found for the reference month.")

        st.markdown("---")

        # ----- MONTHLY COMPARISON -----
        st.subheader("Month-on-Month Spending")
        this_m, last_m, diff, has_data = monthly_comparison(debits_df)
        if has_data:
            if diff < 0:
                st.success(f"You spent **£{abs(diff):,.2f} less** than last month. Great progress!")
            elif diff > 0:
                st.error(f"You spent **£{diff:,.2f} more** than last month. Try to cut back where you can.")
            else:
                st.info("Your spending is about the same as last month.")
            col_m1, col_m2 = st.columns(2)
            col_m1.metric("This Month", f"£{this_m:,.2f}")
            col_m2.metric("Last Month", f"£{last_m:,.2f}", delta=f"£{-diff:,.2f}")
        else:
            st.info("Upload data across at least 2 months to see a comparison.")

        st.markdown("---")

        # ----- SPENDING BY CATEGORY -----
        col_a, col_b = st.columns([3, 1])
        col_a.subheader("Spending by Category")
        adv_cat = col_b.toggle("Advanced", key="adv_cat")

        if adv_cat:
            top6 = totals.head(6).copy()
            other_sum = totals.iloc[6:]["Amount"].sum()
            if other_sum > 0:
                top6 = pd.concat(
                    [top6, pd.DataFrame([{"Category": "Other", "Amount": other_sum}])],
                    ignore_index=True,
                )
            fig_pie = px.pie(top6, values="Amount", names="Category", hole=0.3)
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie.update_layout(legend=dict(orientation="v", x=1.0, y=0.5))
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            for _, row in totals.head(5).iterrows():
                pct = int(min(max(row["Amount"] / total_spent * 100, 0), 100)) if total_spent > 0 else 0
                st.markdown(f"**{row['Category']}** — £{row['Amount']:,.2f}")
                st.progress(pct)

        st.markdown("---")

        # ----- RECURRING BILLS -----
        st.subheader("Likely Recurring Bills")
        recurring = detect_recurring_bills(debits_df)
        if not recurring.empty:
            for _, row in recurring.iterrows():
                st.markdown(f"**{row['Bill']}** — ~£{row['Avg Amount']:,.2f} / {row['Frequency']}  *(seen {row['Months Seen']} months)*")
        else:
            st.info("No recurring bills detected yet. Upload more months of data to improve detection.")

        st.markdown("---")

        # ----- TOP 5 BIGGEST EXPENSES -----
        col_a, col_b = st.columns([3, 1])
        col_a.subheader("Top 5 Biggest Expenses")
        adv_top5 = col_b.toggle("Advanced", key="adv_top5")

        if adv_top5:
            top5_chart = top5.copy()
            top5_chart["Date"] = top5_chart["Date"].dt.strftime("%d %b %Y")
            fig_bar = px.bar(
                top5_chart, x="Amount", y="Category", orientation="h",
                text=top5_chart["Amount"].apply(lambda x: f"£{x:,.2f}"),
                color="Amount", color_continuous_scale="reds"
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(showlegend=False, coloraxis_showscale=False, yaxis_title="")
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            for i, (_, row) in enumerate(top5.iterrows(), 1):
                st.markdown(f"**{i}.** {row['Category']} &nbsp;&nbsp; £{row['Amount']:,.2f}")

        st.markdown("---")

        # ----- SPENDING OVER TIME -----
        col_a, col_b = st.columns([3, 1])
        col_a.subheader("Spending Over Time")
        adv_trend = col_b.toggle("Advanced", key="adv_trend")

        if trend.empty:
            st.info("No spending transactions detected yet.")
        elif adv_trend:
            fig_line = px.line(trend, x="Date", y="Amount", markers=True)
            fig_line.update_traces(line_color="#e05c5c", fill="tozeroy", fillcolor="rgba(224,92,92,0.1)")
            fig_line.update_layout(yaxis_title="£ Spent", xaxis_title="")
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            peak = trend.loc[trend["Amount"].idxmax()]
            st.markdown(f"Highest spending day: **{peak['Date']}** — £{peak['Amount']:,.2f}")
            st.markdown(f"Average daily spend: **£{trend['Amount'].mean():,.2f}**")
            st.markdown(f"Total days with spending: **{len(trend)}**")

        st.markdown("---")

        # ----- TRANSACTIONS TABLE -----
        col_a, col_b = st.columns([3, 1])
        col_a.subheader("Transactions")
        adv_table = col_b.toggle("Advanced", key="adv_table")

        show_cols = ["Date", "Category", "Amount"]
        simple_df = debits_df[show_cols].copy()
        simple_df["Date"]   = simple_df["Date"].dt.strftime("%d %b %Y")
        simple_df["Amount"] = simple_df["Amount"].apply(lambda x: f"£{x:,.2f}")

        if adv_table:
            st.dataframe(debits_df, use_container_width=True)
        else:
            st.dataframe(simple_df, use_container_width=True, hide_index=True)

# =================================================
# ================= AI COACH ======================
# =================================================
elif page == "AI Coach":

    import time
    import random
    import streamlit.components.v1 as components

    # ── Styles ────────────────────────────────────────────────────────────────
    st.markdown(
        """
        <style>
        /* Compact quick-question buttons */
        [data-testid="column"] [data-testid="stButton"] > button {
            font-size: 0.8rem;
            padding: 5px 8px;
            white-space: normal;
            line-height: 1.3;
            min-height: 2.2rem;
        }

        /* ── Unified chat panel ─────────────────────────────────────────────── */

        /* Outer border=True container that holds both messages + input */
        [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stChatInput"]) {
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 14px !important;
            background: rgba(255, 255, 255, 0.03) !important;
            padding: 14px !important;
        }

        /* Inner height container (messages scroll area) — strip its own border */
        [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stChatInput"])
          [data-testid="stVerticalBlockBorderWrapper"] {
            border: none !important;
            background: transparent !important;
            border-radius: 0 !important;
            padding: 0 !important;
        }

        /* Chat input — blend into panel background, no extra chrome */
        [data-testid="stChatInput"] {
            background: transparent !important;
            padding-top: 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("AI Financial Coach")

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY environment variable is not set. Please set it in your .env file.")
        st.stop()

    client = Groq(api_key=api_key)

    # ── Prompts ──────────────────────────────────────────────────────────────
    BASE_SYSTEM_PROMPT = (
        "You are a supportive UK personal finance coach. "
        "Reply ONLY in bullet points — no paragraphs, no headers, no preamble, no disclaimers. "
        "Strict rules — no exceptions:\n"
        "- Maximum 4 bullets total.\n"
        "- Each bullet must be exactly one sentence.\n"
        "- Entire reply must be under 90 words.\n"
        "- Use British English and £ for currency."
    )

    def _build_financial_context() -> str:
        fs = st.session_state.get("fsg_context", {})
        tx = st.session_state.get("tx_std", None)
        lines = []
        income   = fs.get("income")
        expenses = fs.get("expenses")
        savings  = fs.get("savings")
        # Fall back to CSV data if FSG hasn't been run
        if (income is None or income == 0) and tx is not None and not tx.empty:
            _latest = tx["Date"].max().to_period("M")
            _month  = tx[tx["Date"].dt.to_period("M") == _latest]
            income   = float(_month[_month["AmountSigned"] > 0]["AmountSigned"].sum())
            expenses = float(_month[_month["AmountSigned"] < 0]["AmountSigned"].abs().sum())
            savings  = max(
                float(tx[tx["AmountSigned"] > 0]["AmountSigned"].sum()) -
                float(tx[tx["AmountSigned"] < 0]["AmountSigned"].abs().sum()),
                0.0,
            )
        if income:
            remaining = income - (expenses or 0)
            if remaining < 0:
                risk_level = "At Risk"
            elif remaining < income * 0.1:
                risk_level = "Vulnerable"
            else:
                risk_level = "Stable"
            months_of_cover = (savings / expenses) if (expenses or 0) > 0 else None
            lines.append("User Financial Summary:")
            lines.append(f"  Monthly income: £{income:,.2f}")
            lines.append(f"  Monthly expenses: £{expenses:,.2f}" if expenses is not None else "  Monthly expenses: unknown")
            lines.append(f"  Current savings: £{savings:,.2f}" if savings is not None else "  Current savings: unknown")
            lines.append(f"  Monthly surplus/deficit: £{remaining:,.2f}")
            if months_of_cover is not None:
                lines.append(f"  Emergency fund coverage: {months_of_cover:.1f} months")
            lines.append(f"  Risk level: {risk_level}")
        return "\n".join(lines) if lines else ""

    def _build_system_prompt() -> str:
        ctx = _build_financial_context()
        return BASE_SYSTEM_PROMPT + "\n\n" + ctx if ctx else BASE_SYSTEM_PROMPT

    # ── Session-state: migrate old tuple format → dict format ────────────────
    if "chat" not in st.session_state:
        st.session_state.chat = []
    elif st.session_state.chat and isinstance(st.session_state.chat[0], tuple):
        migrated = []
        for item in st.session_state.chat:
            if isinstance(item, tuple) and len(item) == 2:
                r, c = item
                migrated.append({"role": "user" if r == "You" else "assistant", "content": c})
            elif isinstance(item, dict):
                migrated.append(item)
        st.session_state.chat = migrated

    # pending_response: text waiting to be animated on next render
    if "pending_response" not in st.session_state:
        st.session_state.pending_response = None

    def _reset_chat():
        st.session_state.chat = []
        st.session_state.pending_response = None
        st.session_state.pop("profile", None)
        st.session_state.pop("coach_opened", None)
        st.rerun()

    def _api_msgs():
        """Return last 10 chat messages prepended with the system prompt."""
        return [{"role": "system", "content": _build_system_prompt()}] + st.session_state.chat[-10:]

    def typewriter(placeholder, text: str):
        """Reveal text gradually with a natural typing animation."""
        time.sleep(0.35)                          # thinking pause
        displayed = ""
        i = 0
        while i < len(text):
            chunk = random.randint(8, 12)
            displayed += text[i : i + chunk]
            placeholder.markdown(displayed + "▍")
            time.sleep(random.uniform(0.07, 0.09))
            i += chunk
        placeholder.markdown(text)               # final render, no cursor

    def _send_quick(prompt: str):
        """Fetch a quick-question response and queue it for typewriter animation."""
        st.session_state.chat.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=_api_msgs(),
            temperature=0.3,
            max_tokens=150,
        )
        st.session_state.pending_response = resp.choices[0].message.content

    # ── Proactive opening message ─────────────────────────────────────────────
    if (not st.session_state.chat
            and not st.session_state.get("coach_opened")
            and st.session_state.pending_response is None):
        ctx = _build_financial_context()
        if ctx:
            st.session_state["coach_opened"] = True
            with st.spinner("Preparing your personalised summary…"):
                opening_resp = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": "system", "content": _build_system_prompt()},
                        {"role": "user", "content": (
                            "Based on the user's financial data, write a brief opening message. "
                            "Mention their risk level and surplus or deficit. "
                            "Reply in bullet points, max 3 bullets, under 60 words. No preamble."
                        )},
                    ],
                    temperature=0.3,
                    max_tokens=150,
                )
            # Queue for typewriter animation — the container below will play it
            st.session_state.pending_response = opening_resp.choices[0].message.content

    # ── Quick Questions ───────────────────────────────────────────────────────
    st.markdown("##### Quick Questions")
    qq1, qq2, qq3, qq4 = st.columns(4)
    if qq1.button("Improve stability", use_container_width=True, key="qq1"):
        with st.spinner("Thinking…"):
            _send_quick("How can I improve my financial stability?")
        st.rerun()
    if qq2.button("Emergency fund", use_container_width=True, key="qq2"):
        with st.spinner("Thinking…"):
            _send_quick("How long will it take me to build a 3-month emergency fund?")
        st.rerun()
    if qq3.button("Cut expenses", use_container_width=True, key="qq3"):
        with st.spinner("Thinking…"):
            _send_quick("Where can I cut expenses safely?")
        st.rerun()
    if qq4.button("How risky?", use_container_width=True, key="qq4"):
        with st.spinner("Thinking…"):
            _send_quick("How risky is my current financial situation?")
        st.rerun()

    # ── Chat header (title + clear button) ───────────────────────────────────
    _hcol, _bcol = st.columns([5, 1])
    _hcol.markdown("##### 💬 Chat")
    if _bcol.button("Clear chat", key="clear_btn", use_container_width=True):
        _reset_chat()

    # ── Unified chat panel: messages + input in one bordered block ────────────
    with st.container(border=True):

        # Scrollable messages area (fixed height)
        with st.container(height=350):
            if not st.session_state.chat and st.session_state.pending_response is None:
                st.caption("No conversation yet. Ask a quick question above or type below.")
            for _msg in st.session_state.chat:
                with st.chat_message(_msg["role"], avatar="🧑" if _msg["role"] == "user" else "🤖"):
                    st.markdown(_msg["content"])

            # Typewriter animation runs at the bottom of the scroll area
            if st.session_state.pending_response is not None:
                with st.chat_message("assistant", avatar="🤖"):
                    _slot = st.empty()
                    typewriter(_slot, st.session_state.pending_response)
                    st.session_state.chat.append({
                        "role": "assistant",
                        "content": st.session_state.pending_response,
                    })
                    st.session_state.pending_response = None
                    st.rerun()

        # Thin divider between messages and input
        st.markdown(
            '<hr style="margin:6px 0;border:none;border-top:1px solid rgba(255,255,255,0.08);">',
            unsafe_allow_html=True,
        )

        # Chat input — inline inside the panel (not sticky at page bottom)
        _user_input = st.chat_input("Ask about your finances…")

    # Auto-scroll the inner messages area to the latest message / animation
    components.html(
        """
        <script>
        (function() {
            // Walk wrappers in reverse; scroll the first one that overflows (the height container)
            var wrappers = window.parent.document.querySelectorAll(
                '[data-testid="stVerticalBlockBorderWrapper"]'
            );
            for (var i = wrappers.length - 1; i >= 0; i--) {
                var el = wrappers[i];
                if (el.scrollHeight > el.clientHeight) {
                    el.scrollTop = el.scrollHeight;
                    break;
                }
            }
        })();
        </script>
        """,
        height=0,
    )

    # Process new user input (response queued → animation fires on next render)
    if _user_input:
        _text = _user_input.strip()
        if _text:
            st.session_state.chat.append({"role": "user", "content": _text})
            _resp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=_api_msgs(),
                temperature=0.3,
                max_tokens=150,
            )
            st.session_state.pending_response = _resp.choices[0].message.content
            st.rerun()

    # ── Financial Tools (collapsed, secondary) ────────────────────────────────
    st.markdown("---")
    with st.expander("📊 Financial Tools", expanded=False):

        # ── Budget Calculator ──
        st.subheader("Weekly Budget Calculator")
        ft_income    = st.number_input("Monthly income (£)",   value=0.0, key="ft_income")
        ft_housing   = st.number_input("Housing (£)",          value=0.0, key="ft_housing")
        ft_food      = st.number_input("Food (£)",             value=0.0, key="ft_food")
        ft_transport = st.number_input("Transport (£)",        value=0.0, key="ft_transport")
        ft_other     = st.number_input("Other expenses (£)",   value=0.0, key="ft_other")

        if st.button("Calculate weekly budget", key="ft_budget_btn"):
            _total     = ft_housing + ft_food + ft_transport + ft_other
            _remaining = ft_income - _total
            _weekly    = _remaining / 4.33 if _remaining > 0 else 0
            st.write(f"Total expenses: £{_total:.2f}")
            st.write(f"Remaining monthly: £{_remaining:.2f}")
            st.write(f"Weekly spending money: £{_weekly:.2f}")

        st.markdown("---")

        # ── Savings Calculator ──
        st.subheader("Savings Growth Calculator")
        ft_save     = st.number_input("Monthly saving (£)", value=100.0, key="ft_save")
        ft_interest = st.number_input("Annual interest (%)", value=3.0,  key="ft_interest")
        ft_years    = st.number_input("Years",               value=5,    key="ft_years")

        if st.button("Calculate savings growth", key="ft_savings_btn"):
            _months       = int(ft_years * 12)
            _monthly_rate = ft_interest / 100 / 12
            _total        = 0.0
            for _ in range(_months):
                _total = _total * (1 + _monthly_rate) + ft_save
            st.success(f"Estimated savings after {int(ft_years)} years: £{_total:,.2f}")

# =================================================
# ========== FINANCIAL SERVICES GUIDE =============
# =================================================
elif page == "Financial Services Guide":

    st.title("Financial Services Decision Guide")

    # --- Pre-fill from uploaded CSV if available ---
    _prefill_income   = 0.0
    _prefill_expenses = 0.0
    _prefill_savings  = 0.0

    if "tx_std" in st.session_state:
        _tx = st.session_state["tx_std"]
        if not _tx.empty:
            _latest_date    = _tx["Date"].max()
            _latest_period  = _latest_date.to_period("M")
            _tx_month       = _tx[_tx["Date"].dt.to_period("M") == _latest_period]

            _prefill_income   = float(_tx_month[_tx_month["AmountSigned"] > 0]["AmountSigned"].sum())
            _prefill_expenses = float(_tx_month[_tx_month["AmountSigned"] < 0]["AmountSigned"].abs().sum())

            _total_income_all   = float(_tx[_tx["AmountSigned"] > 0]["AmountSigned"].sum())
            _total_expenses_all = float(_tx[_tx["AmountSigned"] < 0]["AmountSigned"].abs().sum())
            _prefill_savings    = max(_total_income_all - _total_expenses_all, 0.0)

        st.info("Using your uploaded transactions to pre-fill this analysis.")

    income   = st.number_input("Monthly income (£)",   value=_prefill_income)
    expenses = st.number_input("Monthly expenses (£)", value=_prefill_expenses)
    savings  = st.number_input("Current savings (£)",  value=_prefill_savings)

    if "fsg_ran" not in st.session_state:
        st.session_state["fsg_ran"] = False

    _btn_col, _reset_col = st.columns([4, 1])
    analyse_clicked = _btn_col.button("Analyse my situation")
    if _reset_col.button("Reset analysis", key="fsg_reset"):
        st.session_state["fsg_ran"] = False
        st.session_state.pop("fsg_context", None)
        st.rerun()

    if analyse_clicked:
        if income == 0:
            st.warning("Enter income first.")
        else:
            st.session_state["fsg_ran"] = True

    if st.session_state["fsg_ran"]:
        remaining = income - expenses

        # Store for AI Coach context
        st.session_state["fsg_context"] = {
            "income": income,
            "expenses": expenses,
            "savings": savings,
        }

        # --- 1. RISK BADGE ---
        if remaining < 0:
            st.error("🔴 At Risk — you are spending more than you earn.")
        elif remaining < income * 0.1:
            st.warning("🟡 Vulnerable — your finances are very tight.")
        else:
            st.success("🟢 Stable — you have breathing room each month.")

        st.markdown("---")

        # --- Recommended services ---
        if remaining < 0:
            deficit = abs(remaining)
            st.markdown(f"**You are overspending by £{deficit:.2f} / month.**")
            st.subheader("Recommended support")
            st.write("• Budget planning tools")
            st.write("• Debt restructuring support")
            st.write("• Financial counselling")
            st.write("• Income assistance programs")
        elif remaining < income * 0.1:
            st.subheader("Recommended services")
            st.write("• Emergency savings account")
            st.write("• Expense tracking tools")
            st.write("• Low-risk savings products")
        else:
            st.subheader("Recommended services")
            st.write("• Investment accounts")
            st.write("• Retirement planning")
            st.write("• Long-term wealth building")

        st.markdown("---")

        # --- 2. EMERGENCY FUND COVERAGE ---
        st.subheader("Emergency Fund Coverage")
        if expenses > 0:
            months_of_cover = savings / expenses
            if months_of_cover < 1:
                risk_label = "🔴 High Risk"
                risk_msg   = "Less than 1 month of cover. Try to build a small buffer as quickly as you can."
            elif months_of_cover < 3:
                risk_label = "🟡 Vulnerable"
                risk_msg   = "1–3 months of cover. You have some protection, but aim for at least 3 months."
            elif months_of_cover < 6:
                risk_label = "🟢 Stable"
                risk_msg   = "3–6 months of cover. You're in a solid position. Keep building if you can."
            else:
                risk_label = "💎 Strong"
                risk_msg   = "6+ months of cover. Excellent resilience — your emergency fund is healthy."

            col_ef1, col_ef2 = st.columns(2)
            col_ef1.metric("Months of cover", f"{months_of_cover:.2f}")
            col_ef2.markdown(f"**{risk_label}**")
            st.caption(risk_msg)
        else:
            st.info("Enter your monthly expenses to calculate emergency fund coverage.")

        st.markdown("---")

        # --- 3. INCOME SHOCK SIMULATION ---
        st.subheader("Income Shock Simulation")
        if "shock_pct" not in st.session_state:
            st.session_state["shock_pct"] = 20
        with st.form(key="shock_form"):
            drop_pct = st.slider(
                "What if your income dropped by (%)",
                0, 50,
                st.session_state["shock_pct"],
            )
            st.caption("Drag then click Apply to update.")
            submitted = st.form_submit_button("Apply")
        if submitted:
            st.session_state["shock_pct"] = drop_pct

        drop_pct_float = st.session_state["shock_pct"] / 100
        new_income    = income * (1 - drop_pct_float)
        new_remaining = new_income - expenses

        sim_col1, sim_col2 = st.columns(2)
        sim_col1.metric("Reduced income", f"£{new_income:,.2f}")
        sim_col2.metric("New monthly balance", f"£{new_remaining:,.2f}")

        _shock_pct_label = int(st.session_state["shock_pct"])
        if new_remaining < 0:
            monthly_deficit = abs(new_remaining)
            if monthly_deficit > 0 and savings > 0:
                months_until_empty = savings / monthly_deficit
                st.warning(
                    f"A {_shock_pct_label}% income drop would leave you **£{monthly_deficit:,.2f} short** each month. "
                    f"Your savings would last approximately **{months_until_empty:.1f} months**."
                )
            elif monthly_deficit > 0:
                st.error(
                    f"A {_shock_pct_label}% income drop would leave you **£{monthly_deficit:,.2f} short** each month "
                    f"with no savings buffer."
                )
        else:
            st.success(
                f"Even with a {_shock_pct_label}% income drop, you'd still have **£{new_remaining:,.2f}** left each month. "
                f"Good resilience!"
            )


# =================================================
# ================= GAMIFICATION ==================
# =================================================
elif page == "Gamification":

    st.title("🏆 Gamification")

    if "unlocked_badges" not in st.session_state:
        st.session_state["unlocked_badges"] = set()

    threshold = st.slider("Low spend day threshold (£)", 0, 50, 10)

    uploaded = st.file_uploader("Upload a different CSV or PDF (optional)", type=["csv", "pdf"])

    if uploaded:
        if uploaded.name.lower().endswith(".pdf"):
            _g_pdf_key   = f"pdf_bytes_{uploaded.name}_{uploaded.size}"
            _g_parse_key = f"pdf_parsed_{uploaded.name}_{uploaded.size}"
            if _g_pdf_key not in st.session_state:
                st.session_state[_g_pdf_key] = uploaded.read()
            _g_pdf_bytes = st.session_state[_g_pdf_key]
            try:
                _g_raw_text = _extract_pdf_text_from_bytes(_g_pdf_bytes)
            except ValueError as e:
                st.error(str(e))
                st.stop()
            if len(_g_raw_text.strip()) < 100:
                st.error(
                    "This PDF looks like a scanned image and cannot be read as text. "
                    "Please export your bank statement as a CSV instead."
                )
                st.stop()
            _g_use_ai = st.checkbox("Use AI PDF parsing (beta)", key="gamif_pdf_ai")
            if not _g_use_ai:
                st.info("Tick the checkbox above to extract transactions with AI, or upload a CSV for best results.")
            elif _g_parse_key not in st.session_state:
                with st.spinner("Analysing your PDF with AI..."):
                    try:
                        _g_std = _groq_parse_pdf_transactions(_g_raw_text)
                        st.session_state["tx_std"] = _g_std
                        st.session_state[_g_parse_key] = True
                    except json.JSONDecodeError:
                        st.error("The AI could not return usable data. Try exporting your statement as CSV.")
                        st.stop()
                    except ValueError as e:
                        st.error(f"{e} Try exporting your statement as CSV.")
                        st.stop()
        else:
            try:
                std = standardise_transactions_csv(uploaded)
                st.session_state["tx_std"] = std
            except ValueError as e:
                st.error(str(e))
                st.stop()

    if "tx_std" in st.session_state:
        std = st.session_state["tx_std"]
        if not uploaded:
            st.info("Using the file you uploaded on the Dashboard.")
    else:
        std = None

    if std is not None:
        norm_df = pd.DataFrame({
            "date":   std["Date"],
            "amount": std["AmountSigned"],
        })
        tx = normalize_transactions(norm_df)

        res = compute_gamification(
            tx,
            threshold_gbp=threshold,
            previously_unlocked=st.session_state["unlocked_badges"],
        )

        for bid in res.newly_unlocked_badge_ids:
            st.session_state["unlocked_badges"].add(bid)

        if res.newly_unlocked_badge_ids:
            st.success(f"🎉 New badge unlocked: {res.newly_unlocked_badge_ids[0]}")

        # --- XP + Level ---
        saved       = res.saved_vs_last_month
        streak      = res.low_spend_streak_days

        st.markdown(f"## 🎮 Level {res.level}")
        st.progress(res.xp_to_next_level / 100)
        st.caption(f"XP: {res.xp_to_next_level} / 100 to next level   •   Total XP: {res.xp}")

        st.markdown("---")

        # --- Streak display ---
        fire_icons = "🔥" * min(streak, 5)
        st.markdown(f"### {fire_icons if fire_icons else '—'}")
        col1, col2 = st.columns(2)
        col1.metric(f"{streak}-Day Discipline Streak", f"≤ £{res.low_spend_threshold_gbp:.0f}/day")
        col2.metric("Saved vs Last Month", f"£{saved:.2f}",
                    help=f"This month: £{res.this_month_spend:.2f} | Last month: £{res.last_month_spend:.2f}")

        st.markdown("---")

        # --- Next goal ---
        st.subheader("🎯 Next Challenge")
        unlocked_ids = {b.id for b in res.badges if b.unlocked}
        challenges   = []

        if "streak3" not in unlocked_ids:
            n = max(3 - streak, 0)
            challenges.append(f"🔥 **{n} more low-spend day{'s' if n != 1 else ''}** → unlock *On a Roll*")
        elif "streak7" not in unlocked_ids:
            n = max(7 - streak, 0)
            challenges.append(f"🏃 **{n} more low-spend day{'s' if n != 1 else ''}** → unlock *One-Week Streak*")

        if "saved50" not in unlocked_ids:
            n_gbp = max(50 - saved, 0)
            challenges.append(f"💸 **Save £{n_gbp:.0f} more** vs last month → unlock *Pocketed It*")
        elif "saved200" not in unlocked_ids:
            n_gbp = max(200 - saved, 0)
            challenges.append(f"🪙 **Save £{n_gbp:.0f} more** vs last month → unlock *Big Saver*")

        if challenges:
            for c in challenges:
                st.markdown(c)
        else:
            st.markdown("🌟 **All current challenges complete!**")

        st.markdown("---")

        # --- Badges ---
        st.subheader("Badges")
        unlocked_badges = [b for b in res.badges if b.unlocked]
        locked_badges   = [b for b in res.badges if not b.unlocked]

        if unlocked_badges:
            badge_cols = st.columns(min(len(unlocked_badges), 3))
            for i, b in enumerate(unlocked_badges):
                badge_cols[i % 3].markdown(f"### {b.icon}\n**{b.title}**\n\n{b.desc}")
        st.markdown("<br>", unsafe_allow_html=True)
        for b in locked_badges:
            st.markdown(f"🔒 {b.icon} **{b.title}** — {b.desc}")

    else:
        st.info("Upload transactions to see your level, streaks, and badges.")
