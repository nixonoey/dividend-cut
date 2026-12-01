import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Dividend Cut Predictor", layout="wide")
st.title("Dividend Cut Predictor by Nixon Oey")
st.caption("Which high-dividend S&P 500 stocks are likely to cut their dividend next year?")

# ---------- load the files made in the Colab notebook ----------
model = json.load(open("model.json"))
scores = pd.read_csv("scores.csv")
examples = pd.read_csv("test_examples.csv")

FEATURES = model["features"]
COEF = model["coefs"]
MEANS = model["means"]
LIMITS = model["limits"]
MED, HIGH = model["risk_medium"], model["risk_high"]

LABELS = {
    "payout_ratio": "Payout ratio (dividends / net income)",
    "fcf_coverage": "FCF coverage (free cash flow / dividends)",
    "debt_ebitda": "Debt / EBITDA",
    "interest_coverage": "Interest coverage (EBITDA / interest)",
    "cash_assets": "Cash / assets",
    "div_yield": "Dividend yield",
    "sales_growth": "Sales growth this year",
    "margin_change": "Change in operating margin",
    "stock_return": "Stock return this year",
}
SHORT = {
    "payout_ratio": "Payout ratio", "fcf_coverage": "FCF coverage", "debt_ebitda": "Debt/EBITDA",
    "interest_coverage": "Interest coverage", "cash_assets": "Cash/assets", "div_yield": "Dividend yield",
    "sales_growth": "Sales growth", "margin_change": "Margin change", "stock_return": "Stock return",
}


def cut_prob(x):
    """Logit: chance of cut = 1 / (1 + e^-(const + sum of coef * ratio))"""
    z = COEF["const"] + sum(COEF[f] * x[f] for f in FEATURES)
    return 1 / (1 + np.exp(-z))


def risk_level(p):
    if p >= HIGH:
        return "High"
    if p >= MED:
        return "Medium"
    return "Low"


def gauge(p):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p * 100,
        number={"suffix": "%", "valueformat": ".1f"},
        title={"text": f"Chance of dividend cut — {risk_level(p)} risk"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "black"},
            "steps": [
                {"range": [0, MED * 100], "color": "#c8e6c9"},
                {"range": [MED * 100, HIGH * 100], "color": "#fff3b0"},
                {"range": [HIGH * 100, 100], "color": "#ffcdd2"},
            ],
        },
    ))
    fig.update_layout(height=300, margin=dict(t=60, b=10, l=30, r=30))
    return fig


@st.cache_data(ttl=60 * 60 * 24)
def dividend_history(ticker):
    d = yf.Ticker(ticker).dividends
    if d.empty:
        return d
    yearly = d.groupby(d.index.year).sum()
    yearly.index.name = "Year"
    return yearly[yearly.index >= 2010]


def first_value(stmt, names, year=0):
    """Annual value of the first row name that exists. year=0 is the latest year, year=1 the year before."""
    for n in names:
        if stmt is not None and n in stmt.index:
            v = stmt.loc[n].dropna()
            if len(v) > year:
                return float(v.iloc[year])
    return np.nan


def make_ratios_one(d):
    """Same ratio recipe as the Colab notebook, for one company."""
    r = {
        "payout_ratio": d["dvc"] / d["ni"] if d["ni"] > 0 else 3.0,
        "fcf_coverage": (d["oancf"] - d["capx"]) / d["dvc"],
        "debt_ebitda": d["debt"] / d["oibdp"] if d["oibdp"] > 0 else 10.0,
        "interest_coverage": d["oibdp"] / d["xint"] if d["xint"] > 0 else 50.0,
        "cash_assets": d["che"] / d["at"],
        "div_yield": d["div_yield"],
        "sales_growth": d["sale"] / d["prev_sale"] - 1,
        "margin_change": d["oibdp"] / d["sale"] - d["prev_oibdp"] / d["prev_sale"],
        "stock_return": d["stock_return"],
    }
    for f, (lo, hi) in LIMITS.items():
        if not np.isfinite(r[f]):
            return None
        r[f] = float(min(max(r[f], lo), hi))
    return r


@st.cache_data(ttl=60 * 60)
def live_lookup(ticker):
    """Pull one company from yfinance and build its ratios. Returns (ratios, error, name, sector)."""
    t = yf.Ticker(ticker)
    hist = t.history(period="1y", auto_adjust=False)
    if hist.empty:
        return None, f"No price data found for '{ticker}'. Check the ticker.", ticker, ""
    name, sector = ticker, ""
    try:
        info = t.info
        name = info.get("shortName") or ticker
        sector = info.get("sector") or ""
    except Exception:
        pass
    ttm_div = float(hist["Dividends"].sum()) if "Dividends" in hist else 0.0
    if ttm_div <= 0:
        return None, f"{name} paid no dividend in the last 12 months, so there is no dividend to cut.", name, sector
    price = float(hist["Close"].dropna().iloc[-1])
    adj = (hist["Adj Close"] if "Adj Close" in hist else hist["Close"]).dropna()
    inc, cf, bs = t.income_stmt, t.cashflow, t.balance_sheet
    d = {
        "ni": first_value(inc, ["Net Income Common Stockholders", "Net Income"]),
        "oibdp": first_value(inc, ["EBITDA", "Normalized EBITDA"]),
        "xint": first_value(inc, ["Interest Expense", "Interest Expense Non Operating"]),
        "oancf": first_value(cf, ["Operating Cash Flow"]),
        "capx": abs(first_value(cf, ["Capital Expenditure"])),
        "dvc": abs(first_value(cf, ["Cash Dividends Paid", "Common Stock Dividend Paid"])),
        "debt": first_value(bs, ["Total Debt"]),
        "che": first_value(bs, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"]),
        "at": first_value(bs, ["Total Assets"]),
        "sale": first_value(inc, ["Total Revenue", "Operating Revenue"]),
        "prev_sale": first_value(inc, ["Total Revenue", "Operating Revenue"], year=1),
        "prev_oibdp": first_value(inc, ["EBITDA", "Normalized EBITDA"], year=1),
        "div_yield": ttm_div / price,
        "stock_return": float(adj.iloc[-1] / adj.iloc[0] - 1),
    }
    for c in ["capx", "xint", "debt", "che"]:
        if not np.isfinite(d[c]):
            d[c] = 0.0
    needed = ["ni", "oibdp", "oancf", "dvc", "at", "sale", "prev_sale", "prev_oibdp"]
    if any(not np.isfinite(d[c]) for c in needed) or d["dvc"] <= 0 or d["at"] <= 0 \
            or d["sale"] <= 0 or d["prev_sale"] <= 0:
        return None, f"Yahoo Finance is missing some financial statement numbers for {name}, so it can't be scored.", name, sector
    r = make_ratios_one(d)
    if r is None:
        return None, f"Couldn't calculate all ratios for {name}.", name, sector
    return r, None, name, sector


def show_detail(pick, actual):
    p = cut_prob(actual)

    left, right = st.columns(2)
    with left:
        st.plotly_chart(gauge(p))
    with right:
        st.markdown("**What's driving the risk** (compared with an average dividend payer)")
        contrib = pd.Series({SHORT[f]: COEF[f] * (actual[f] - MEANS[f]) for f in FEATURES}).sort_values()
        bar = go.Figure(go.Bar(
            x=contrib.values, y=contrib.index, orientation="h",
            marker_color=["#d32f2f" if v > 0 else "#388e3c" for v in contrib.values],
        ))
        bar.update_layout(height=300, margin=dict(t=10, b=10, l=10, r=10),
                          xaxis_title="← lowers risk   |   raises risk →")
        st.plotly_chart(bar)

    st.markdown("**Dividend per share by year** (current year is partial)")
    hist = dividend_history(pick)
    if hist.empty:
        st.info("No dividend history found on yfinance.")
    else:
        st.line_chart(hist, y_label="Dividends per share ($)")

    st.markdown("**What if?** Move the sliders to change this company's numbers and see the new risk.")
    new = {}
    cols = st.columns(3)
    for i, f in enumerate(FEATURES):
        lo, hi = LIMITS[f]
        new[f] = cols[i % 3].slider(LABELS[f], float(lo), float(hi), float(actual[f]),
                                    step=(hi - lo) / 200, key=f"{f}_{pick}")
    p_new = cut_prob(new)
    st.metric("New chance of cut", f"{p_new * 100:.1f}%",
              delta=f"{(p_new - p) * 100:+.1f} pts", delta_color="inverse")


scores["risk_level"] = scores["cut_prob"].apply(risk_level)

tab1, tab2, tab3, tab4 = st.tabs(["Risk Ranking", "Stock Detail", "Model Results", "About"])

# ---------- TAB 1: ranking table ----------
with tab1:
    st.subheader("50 highest-dividend S&P 500 stocks, ranked by chance of a cut")
    st.write(f"Scored on {scores['scored_on'].iloc[0]} using the latest yfinance data. "
             "Financials and Real Estate are excluded (see About).")

    c1, c2, c3 = st.columns(3)
    c1.metric("High risk", int((scores["risk_level"] == "High").sum()))
    c2.metric("Medium risk", int((scores["risk_level"] == "Medium").sum()))
    c3.metric("Low risk", int((scores["risk_level"] == "Low").sum()))

    table = scores[["ticker", "company", "sector", "div_yield", "payout_ratio", "fcf_coverage",
                    "cut_prob", "risk_level"]].copy()
    table["div_yield"] = (table["div_yield"] * 100).round(2)
    table["payout_ratio"] = (table["payout_ratio"] * 100).round(0)
    table["fcf_coverage"] = table["fcf_coverage"].round(2)
    table["cut_prob"] = (table["cut_prob"] * 100).round(1)
    table.columns = ["Ticker", "Company", "Sector", "Yield %", "Payout %", "FCF coverage (x)",
                     "Chance of cut %", "Risk"]
    table.index = range(1, len(table) + 1)
    st.dataframe(table, height=600)

# ---------- TAB 2: one stock ----------
with tab2:
    mode = st.radio("Choose a stock", ["From the top 50 list", "Type any ticker (live)"], horizontal=True)

    if mode == "From the top 50 list":
        pick = st.selectbox(
            "Pick a stock (sorted from riskiest)",
            scores["ticker"],
            format_func=lambda t: f"{t} — {scores.loc[scores.ticker == t, 'company'].iloc[0]}",
        )
        row = scores[scores["ticker"] == pick].iloc[0]
        show_detail(pick, {f: float(row[f]) for f in FEATURES})
    else:
        typed = st.text_input("Type a stock ticker (e.g. KO, T, MMM) and press Enter").strip().upper()
        if typed:
            with st.spinner(f"Pulling {typed} from Yahoo Finance and scoring it..."):
                try:
                    ratios, err, name, sector = live_lookup(typed)
                except Exception:
                    ratios, err, name, sector = None, "Yahoo Finance didn't respond. Try again in a minute.", typed, ""
            if err:
                st.warning(err)
            else:
                st.subheader(f"{typed} — {name}")
                st.caption("Scored live with the latest yfinance data and the same logit model.")
                if sector in ("Financial Services", "Real Estate"):
                    st.warning("This is a bank, insurer or real estate company. The model was trained without "
                               "these, so treat this score with caution.")
                show_detail(typed, ratios)

# ---------- TAB 3: how well the model did ----------
with tab3:
    st.subheader("Test: trained on cuts from 2001–2022, tested on real cuts from 2023–2025")
    st.write("The model never saw the 2023–2025 data while learning.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC — Logit (used)", f"{model['auc_logit']:.3f}")
    c2.metric("AUC — OLS", f"{model['auc_ols']:.3f}")
    c3.metric("Training rows / cuts", f"{model['n_train']:,} / {model['cuts_train']:,}")
    c4.metric("Test rows / cuts", f"{model['n_test']:,} / {model['cuts_test']:,}")
    st.caption("AUC: 0.5 = coin flip, 1.0 = perfect. It measures how often the model puts companies "
               f"that really cut above companies that didn't. OLS gave {model['ols_out_of_range']} "
               "impossible predictions (below 0% or above 100%) on the test data.")

    st.markdown("**If we flag the riskiest companies, how many real cuts do we catch?**")
    ct = pd.DataFrame(model["caught_table"])
    ct.columns = ["Flag top %", "Companies flagged", "Cuts caught", "% of all cuts caught",
                  "% of flags correct"]
    st.dataframe(ct, hide_index=True)

    st.markdown("**What the model learned** (logit coefficients)")
    coef_tbl = pd.DataFrame({
        "Ratio": [SHORT[f] for f in FEATURES],
        "Coefficient": [round(COEF[f], 3) for f in FEATURES],
        "Effect": ["Raises risk" if COEF[f] > 0 else "Lowers risk" for f in FEATURES],
        "p-value": [round(model["pvalues"][f], 3) for f in FEATURES],
    })
    st.dataframe(coef_tbl, hide_index=True)

    st.markdown("**Real examples from the test period**")
    kind = st.radio("Show", ["Caught", "Missed", "False alarm"], horizontal=True)
    ex = examples[examples["type"] == kind].copy()
    ex["logit_pred"] = (ex["logit_pred"] * 100).round(1)
    ex = ex.rename(columns={"conm": "Company", "tic": "Ticker", "fyear": "Data year",
                            "cut_year": "Cut year", "logit_pred": "Predicted chance %",
                            "payout_ratio": "Payout ratio", "fcf_coverage": "FCF coverage",
                            "debt_ebitda": "Debt/EBITDA"})
    st.dataframe(ex.drop(columns="type").round(2), hide_index=True)

# ---------- TAB 4: about ----------
with tab4:
    st.subheader("About this project")
    st.markdown("""
**Problem:** Some companies keep paying dividends they can't afford. They earn less than they pay out,
don't have enough cash, or have too much debt. Eventually they cut the dividend, and investors lose
their income and money on the stock. These are called **dividend traps**.

**Historical data:** WRDS Compustat annual data, 2000–2025, U.S. dividend-paying companies.

**Predictors:** the level of six ratios (payout, FCF coverage, debt/EBITDA, interest coverage, cash/assets,
dividend yield) plus three changes this year (sales growth, change in operating margin, stock return).
A company whose numbers just got worse is more likely to cut than one that has always looked the same.

**Cut = 1** if dividends per share (adjusted for stock splits) drop 25% or more the next year, otherwise 0.

**Models:** Logit (main) and OLS (comparison). Logit always gives a chance between 0% and 100%;
OLS can give impossible values.

**Live data:** yfinance — latest annual financial statements and the last 12 months of dividends.

**Excluded:** Financials and Real Estate. Banks don't report EBITDA, and REITs are legally required
to pay out 90% of their income, so the same ratios don't mean the same thing for them.

**Risk levels:** Medium = riskier than 70% of past dividend payers. High = top 10% riskiest.

**Limits:** The model only sees financial statements. It can't predict sudden shocks (like COVID)
or management decisions with no warning in the numbers.
""")
