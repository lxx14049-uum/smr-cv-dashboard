"""
SMR CV Rubber Price Forecasting Dashboard
SQQSK3163 Forecasting Methods - Group 5

Flow: every method in each topic  ->  best method of each topic  ->  best model of the three.

Run locally:  streamlit run app.py
Data: the CSV/JSON files in data/ (results from the group report).
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="SMR CV Price Forecasting Dashboard", page_icon="📈", layout="wide")
HERE = Path(__file__).parent
DATA = HERE / "data" if (HERE / "data" / "prices.csv").exists() else HERE   # works with or without the data folder


# ====================================================================== data
@st.cache_data
def load():
    prices = pd.read_csv(DATA / "prices.csv", parse_dates=["date"])
    test = pd.read_csv(DATA / "test_forecasts.csv", parse_dates=["date"])
    future = pd.read_csv(DATA / "future_forecasts.csv", parse_dates=["date"])
    acc = pd.read_csv(DATA / "accuracy.csv").set_index("model")
    det = json.loads((DATA / "details.json").read_text(encoding="utf-8"))
    return prices, test, future, acc, det


prices, test, future, acc, det = load()
TOPICS = det["topics"]
WIN = det["winners"]                                   # best method of each topic (group decision)
FINAL = list(WIN.values())
BEST = min(FINAL, key=lambda m: acc.loc[m, "MAPE"])    # best of the three finalists
RANKED = sorted(FINAL, key=lambda m: acc.loc[m, "MAPE"])
M4 = ["MAE", "MSE", "RMSE", "MAPE"]

COLOR = {"Naïve": "#6a4ce2", "Moving Average (k=2)": "#ff4f00", "Single Exponential Smoothing (α=0.999)": "#b07d00",
         "Linear Trend Regression": "#257de0", "Seasonal Dummy Regression": "#c2417a", "ARIMA(1,1,0)": "#008f72"}
ACT, GRID, MUTED, SOFT, FC = "#111214", "#e3e5e8", "#5b6069", "#f1f2f4", "#fff1ea"
TOPIC_ICON = {"Topic 3": "①", "Topic 4": "②", "Topic 5": "③"}
fmt_m = lambda d: pd.Timestamp(d).strftime("%b %Y")
r2 = lambda x: f"{x + 1e-9:,.2f}"
last = prices.iloc[-1]


def lay(fig, h=420, ytitle="Price (sen/kg)", legend=True):
    fig.update_layout(
        height=h, margin=dict(l=10, r=10, t=36 if legend else 10, b=10), hovermode="x unified",
        plot_bgcolor="white", paper_bgcolor="white", font=dict(size=13, color="#374151"), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        yaxis=dict(title=ytitle, gridcolor=GRID, zeroline=False, tickformat=",.0f"),
        xaxis=dict(gridcolor=GRID, showspikes=True, spikecolor="#9ca3af", spikethickness=1, spikedash="dot"))
    return fig


def actual_vs(models, height=420):
    fig = go.Figure(go.Scatter(x=test.date, y=test.actual, name="Actual price", mode="lines",
                               line=dict(color=ACT, width=2.6), hovertemplate="Actual %{y:,.2f}<extra></extra>"))
    for m in models:
        fig.add_trace(go.Scatter(x=test.date, y=test[m], name=m, mode="lines",
                                 line=dict(color=COLOR[m], width=2.6 if m == BEST else 2, dash="dash"),
                                 hovertemplate=f"{m} " + "%{y:,.2f}<extra></extra>"))
    return lay(fig, height)


def acc_table(models, extra_best=True):
    t = acc.loc[models, M4].copy()
    t.index.name = "Model"
    t = t.rename(columns={"MAPE": "MAPE (%)"})
    sty = t.style.format("{:,.4f}")
    if extra_best:
        sty = sty.highlight_min(color="#ffe3d6", axis=0)
    return sty


def bars(models, metric, height=None):
    s = acc.loc[models, metric].sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                           marker=dict(color=[COLOR[m] for m in s.index], cornerradius=4),
                           text=[f"{v:,.2f}{'%' if metric == 'MAPE' else ''}" for v in s.values], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: <b>%{x:,.4f}</b><extra></extra>"))
    fig.update_layout(height=height or 70 + 52 * len(s), margin=dict(l=10, r=50, t=10, b=10), plot_bgcolor="white",
                      paper_bgcolor="white", font=dict(size=13, color="#374151"), bargap=0.35,
                      xaxis=dict(title=f"{metric}{' (%)' if metric == 'MAPE' else ''} – lower is better", gridcolor=GRID,
                                 range=[0, float(s.max()) * 1.22]),
                      yaxis=dict(autorange="reversed"))
    return fig


# ====================================================================== style
st.markdown("""<style>
.block-container{padding-top:1.4rem;max-width:1260px}
h1{font-weight:600!important;letter-spacing:-.01em}
.sub{color:#5b6069;margin-top:-.6rem}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:.6rem 0 1rem}
.card{background:#f1f2f4;border-radius:10px;padding:11px 14px}
.card .l{font-size:.76rem;color:#5b6069}
.card .v{font-size:1.02rem;font-weight:600;color:#111214;margin-top:2px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;margin:.2rem 0 .4rem}
.kpi{border:1px solid #e3e5e8;border-radius:12px;padding:14px 16px}
.kpi .l{font-size:.8rem;color:#5b6069}
.kpi .v{font-size:1.6rem;font-weight:600;line-height:1.2}
.kpi .s{font-size:.8rem;color:#5b6069}
.kpi.acc{border-color:#ff4f00;background:#fff6f1}.kpi.acc .v{color:#ff4f00}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:.4rem 0 .2rem}
.step{border-radius:12px;padding:14px 16px;background:#f1f2f4}
.step .n{font-size:.78rem;color:#5b6069}.step .t{font-weight:600;font-size:1.02rem;margin:.1rem 0}
.step .d{font-size:.88rem;color:#374151}
.step.last{background:#111214;color:#fff}.step.last .n,.step.last .d{color:#d1d5db}.step.last .t{color:#ff6a2a}
.win{border-left:5px solid #ff4f00;background:#fff6f1;border-radius:8px;padding:12px 16px;margin:.6rem 0}
.win b.t{color:#ff4f00}
.fin{border-radius:12px;padding:14px 16px;border:1px solid #e3e5e8;height:100%}
.fin .tp{font-size:.8rem;color:#5b6069}.fin .nm{font-weight:600;font-size:1.05rem;margin:.15rem 0}
.fin .mp{font-size:1.5rem;font-weight:600}
.fin.best{border:2px solid #ff4f00;background:#fff6f1}.fin.best .mp{color:#ff4f00}
.sel{background:#111214;color:#f3f4f6;border-radius:14px;padding:22px 26px;margin:.4rem 0}
.sel .k{font-size:.85rem;color:#c4c8ce}.sel h2{color:#ff6a2a!important;margin:.1rem 0 .5rem!important}
.sel li{margin-bottom:.3rem}
.tag{display:inline-block;background:#fff1ea;color:#c23d00;border:1px solid #ff4f00;border-radius:20px;padding:2px 12px;font-size:.8rem;font-weight:600}
.stTabs [data-baseweb="tab-list"]{gap:6px}
.stTabs [data-baseweb="tab"]{padding:10px 16px;border-radius:8px 8px 0 0;font-weight:500}
</style>""", unsafe_allow_html=True)

# ====================================================================== header (requirement 1 & 2)
st.title("SMR CV Rubber Price Forecasting Dashboard")
st.markdown('<p class="sub">Rubber grade: <b>Standard Malaysian Rubber – Constant Viscosity (SMR CV)</b> · '
            'SQQSK3163 Forecasting Methods · Group 5</p>', unsafe_allow_html=True)
cards = [("Data source", "Malaysian Rubber Board (LGM)"), ("Unit", "sen per kg"), ("Frequency", "Monthly average price"),
         ("Observation period", f"{fmt_m(prices.date.min())} – {fmt_m(prices.date.max())} ({len(prices)} months)"),
         ("Training / test", f"{det['meta']['ntr']} months / {det['meta']['nte']} months (80:20)")]
st.markdown('<div class="cards">' + "".join(f'<div class="card"><div class="l">{a}</div><div class="v">{b}</div></div>'
                                             for a, b in cards) + "</div>", unsafe_allow_html=True)

tabs = st.tabs(["🏠 Overview", "① Methods in each topic", "② Best of each topic → best model", "③ Forecasts", "🧪 Model lab"])

# ====================================================================== TAB 0 overview
with tabs[0]:
    b = acc.loc[BEST]
    nxt = RANKED[1]
    k = [("Latest price", r2(last.price) + " sen/kg", fmt_m(last.date), ""),
         ("Best model", BEST, "chosen from 3 topic winners", "acc"),
         ("Test MAPE (best model)", f"{b.MAPE:.2f}%", f"next best {acc.loc[nxt, 'MAPE']:.2f}% ({nxt})", ""),
         (f"Forecast {fmt_m(future.date.iloc[0])}", r2(future[BEST].iloc[0]) + " sen/kg", "FORECAST · " + BEST, "acc")]
    st.markdown('<div class="kpis">' + "".join(f'<div class="kpi {c}"><div class="l">{a}</div><div class="v">{v}</div>'
                                                f'<div class="s">{s}</div></div>' for a, v, s, c in k) + "</div>",
                unsafe_allow_html=True)

    st.subheader("How the best model was chosen")
    n3 = sum(len(TOPICS[t]["models"]) for t in TOPICS)
    st.markdown(f"""<div class="flow">
      <div class="step"><div class="n">Step 1</div><div class="t">{n3} methods across 3 topics</div>
        <div class="d">Topic 3: Naïve, Moving Average, Single Exponential Smoothing · Topic 4: Linear Trend, Seasonal Dummy ·
        Topic 5: four ARIMA candidates</div></div>
      <div class="step"><div class="n">Step 2</div><div class="t">Best method of each topic</div>
        <div class="d">{' · '.join(WIN.values())}</div></div>
      <div class="step last"><div class="n">Step 3</div><div class="t">Best model: {BEST}</div>
        <div class="d">Lowest test-set MAE, MSE, RMSE and MAPE of the three finalists</div></div></div>""",
                unsafe_allow_html=True)

    st.subheader("Historical monthly prices")      # requirement 3
    c1, c2 = st.columns([3, 1])
    with c1:
        dmin, dmax = prices.date.min().to_pydatetime(), prices.date.max().to_pydatetime()
        rng = st.slider("Filter the period", min_value=dmin, max_value=dmax, value=(dmin, dmax), format="MMM YYYY")
    with c2:
        shade = st.checkbox("Shade test period", value=True)
    v = prices[(prices.date >= pd.Timestamp(rng[0])) & (prices.date <= pd.Timestamp(rng[1]))]
    fig = go.Figure(go.Scatter(x=v.date, y=v.price, mode="lines", name="Actual price", line=dict(color=ACT, width=2),
                               hovertemplate="%{x|%b %Y}: <b>%{y:,.2f}</b> sen/kg<extra></extra>"))
    ts = test.date.iloc[0]
    if shade and len(v) and v.date.max() >= ts:
        fig.add_vrect(x0=max(ts, v.date.min()), x1=v.date.max(), fillcolor=SOFT, opacity=1, layer="below", line_width=0,
                      annotation_text="Test period", annotation_position="top left")
    st.plotly_chart(lay(fig, 380, legend=False), use_container_width=True)
    if len(v):
        hi, lo = v.loc[v.price.idxmax()], v.loc[v.price.idxmin()]
        m = st.columns(4)
        m[0].metric("Average (sen/kg)", r2(v.price.mean()))
        m[1].metric(f"Highest · {fmt_m(hi.date)}", r2(hi.price))
        m[2].metric(f"Lowest · {fmt_m(lo.date)}", r2(lo.price))
        m[3].metric(f"Change {fmt_m(v.date.iloc[0])} → {fmt_m(v.date.iloc[-1])}", f"{(v.price.iloc[-1] / v.price.iloc[0] - 1) * 100:+.1f}%")

    st.subheader("Key findings and limitations")   # requirement 8
    f1, f2 = st.columns(2)
    with f1:
        st.markdown(f"""**Key findings**
- SMR CV prices peaked at **1,747.13 sen/kg (Feb 2011)**, fell to **553.71 sen/kg (Jan 2016)** and rose again from late 2023 to **{r2(last.price)} sen/kg ({fmt_m(last.date)})**.
- Topic winners: **{WIN['Topic 3']}** (Topic 3), **{WIN['Topic 4']}** (Topic 4) and **{WIN['Topic 5']}** (Topic 5).
- **{BEST}** is the best overall model, with a test MAPE of **{acc.loc[BEST, 'MAPE']:.2f}%**, ahead of {RANKED[1]} ({acc.loc[RANKED[1], 'MAPE']:.2f}%) and {RANKED[2]} ({acc.loc[RANKED[2], 'MAPE']:.2f}%).
- There is **no significant monthly seasonal pattern** in SMR CV prices (partial F-test p = 0.9631).""")
    with f2:
        st.markdown("""**Limitations**
- None of the models captured the sharp price swings after 2023; all finalists forecast below the actual price in most test months.
- The models use past prices only and leave out drivers such as weather, crude oil prices, exchange rates and global tyre demand.
- Forecasts more than a few months ahead are highly uncertain: use them as a guide, not a guarantee.
- Results depend on the 80:20 split; a different test period could change the ranking.""")

# ====================================================================== TAB 1 methods per topic
with tabs[1]:
    st.markdown("Every method was fitted on the **training data (Jan 2009 – Apr 2023)** and scored on the "
                "**43 test months (May 2023 – Nov 2026)**. Pick a topic to see its methods and why one was chosen.")
    tt = st.tabs([f"{TOPIC_ICON[t]} {t}: {TOPICS[t]['title']}" for t in TOPICS])
    for tab, t in zip(tt, TOPICS):
        info, models, winner = TOPICS[t], TOPICS[t]["models"], WIN[t]
        with tab:
            if t == "Topic 5":
                st.markdown("**Candidate ARIMA models** (estimated in SAS PROC ARIMA, maximum likelihood, on the training data)")
                cand = pd.DataFrame(info["candidates"], columns=["Model", "Estimates (p-value)", "AIC", "SBC", "Remark"])
                st.dataframe(cand.style.format({"AIC": "{:.2f}", "SBC": "{:.2f}"}).highlight_min(subset=["AIC", "SBC"], color="#ffe3d6"),
                             hide_index=True, use_container_width=True)
                c1, c2 = st.columns([3, 2])
                with c1:
                    fig = go.Figure(go.Bar(x=[r[2] for r in info["candidates"]], y=[r[0] for r in info["candidates"]], orientation="h",
                                           marker=dict(color=["#008f72" if r[0] == winner else "#c7ccd2" for r in info["candidates"]], cornerradius=4),
                                           text=[f"{r[2]:.2f}" for r in info["candidates"]], textposition="outside"))
                    fig.update_layout(height=250, margin=dict(l=10, r=40, t=10, b=10), plot_bgcolor="white",
                                      xaxis=dict(title="AIC – lower is better", range=[1850, 1900], gridcolor=GRID), yaxis=dict(autorange="reversed"))
                    st.plotly_chart(fig, use_container_width=True)
                with c2:
                    st.markdown("**Ljung-Box test on ARIMA(1,1,0) residuals**")
                    lj = pd.DataFrame(info["ljung"], columns=["Lag", "p-value"])
                    lj["Result"] = np.where(lj["p-value"] > 0.05, "White noise ✓", "Autocorrelated")
                    st.dataframe(lj.style.format({"p-value": "{:.4f}"}), hide_index=True, use_container_width=True)
            else:
                c1, c2 = st.columns([3, 2])
                with c1:
                    st.markdown("**Test-set accuracy**")
                    st.dataframe(acc_table(models), use_container_width=True)
                    st.caption("Orange = lowest (best) value in each column.")
                with c2:
                    st.plotly_chart(bars(models, "MAPE", 70 + 60 * len(models)), use_container_width=True)
                if t == "Topic 3":
                    with st.expander("How k and α were chosen (training data)"):
                        a, bcol = st.columns(2)
                        ma = pd.DataFrame(info["ma_k"], columns=["k", "Training MSE"])
                        fig = go.Figure(go.Bar(x=ma.k, y=ma["Training MSE"], marker=dict(color=["#ff4f00" if kk == 2 else "#c7ccd2" for kk in ma.k], cornerradius=4)))
                        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", title="Moving Average: training MSE by k",
                                          xaxis=dict(title="k", dtick=1), yaxis=dict(gridcolor=GRID, tickformat=",.0f"))
                        a.plotly_chart(fig, use_container_width=True)
                        sa = pd.DataFrame(info["ses_alpha"], columns=["alpha", "Training MSE"])
                        fig = go.Figure(go.Scatter(x=sa.alpha, y=sa["Training MSE"], mode="lines+markers", line=dict(color="#b07d00")))
                        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", title="SES: training MSE by α (best α = 0.999)",
                                          xaxis=dict(title="α"), yaxis=dict(gridcolor=GRID, tickformat=",.0f"))
                        bcol.plotly_chart(fig, use_container_width=True)
                if t == "Topic 4":
                    st.markdown("**Model fit on the training data**")
                    st.dataframe(pd.DataFrame(info["stats"], columns=["Criterion", "Linear Trend", "Seasonal Dummy"]),
                                 hide_index=True, use_container_width=True)
            st.markdown(f"**Actual vs forecast – test period ({t})**")
            st.plotly_chart(actual_vs(models, 380), use_container_width=True)
            if t == "Topic 3":
                st.caption("The Naïve (844.97) and Single Exponential Smoothing (845.03) forecasts are almost identical, so their lines overlap.")
            st.markdown(f'<div class="win">🏆 <b class="t">{t} winner: {winner}</b><br>{info["reason"]}</div>', unsafe_allow_html=True)

# ====================================================================== TAB 2 finalists -> best (requirements 4, 5, 6)
with tabs[2]:
    st.markdown("The winner of each topic goes forward. The three finalists are compared on the same 43 test months.")
    cols = st.columns(3)
    for c, t in zip(cols, TOPICS):
        m = WIN[t]
        c.markdown(f'<div class="fin {"best" if m == BEST else ""}"><div class="tp">{TOPIC_ICON[t]} {t} winner · {TOPICS[t]["title"]}</div>'
                   f'<div class="nm">{m}</div><div class="mp">{acc.loc[m, "MAPE"]:.2f}%</div><div class="tp">test MAPE'
                   f'{" · BEST MODEL" if m == BEST else ""}</div></div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("Actual vs forecast – test period")
    chosen = st.multiselect("Finalists to show", FINAL, default=FINAL)
    st.plotly_chart(actual_vs(chosen), use_container_width=True)
    with st.expander("Show the numbers"):
        tb = test[["date", "actual"] + FINAL].copy()
        tb["date"] = tb.date.dt.strftime("%b %Y")
        st.dataframe(tb.rename(columns={"date": "Month", "actual": "Actual"}).style.format(precision=2), hide_index=True, use_container_width=True)

    st.subheader("Comparing the three finalists")
    metric = st.radio("Rank by", ["MAPE", "MAE", "RMSE", "MSE"], horizontal=True,
                      captions=["average % error", "average error (sen/kg)", "penalises big misses (sen/kg)", "squared error"])
    c1, c2 = st.columns([1, 1])
    c1.plotly_chart(bars(FINAL, metric), use_container_width=True)
    with c2:
        st.dataframe(acc_table(RANKED), use_container_width=True)
        st.caption("Lower is better for every measure. Orange = best value in each column.")

    b, nb = acc.loc[BEST], acc.loc[RANKED[1]]
    allbest = all(acc.loc[BEST, x] <= acc.loc[m, x] for m in FINAL for x in M4)
    st.markdown(f"""<div class="sel"><div class="k">Selected model</div><h2>{BEST}</h2>
      <b>Why this model?</b><ul>
      <li>{"Lowest MAE, MSE, RMSE <u>and</u> MAPE of the three finalists" if allbest else "Lowest test MAPE of the three finalists"}
       (MAPE {b.MAPE:.2f}% vs {nb.MAPE:.2f}% for {RANKED[1]} and {acc.loc[RANKED[2], 'MAPE']:.2f}% for {RANKED[2]}).</li>
      <li>On average its forecasts were about {b.MAE:,.0f} sen/kg from the actual price.</li>
      <li>It uses the most recent prices, so it adjusts to a new price level faster than a fitted trend line.</li></ul>
      <span style="color:#c4c8ce">Method: {b.specification}.</span></div>""", unsafe_allow_html=True)

# ====================================================================== TAB 3 forecasts (requirement 7)
with tabs[3]:
    st.markdown('<span class="tag">FORECAST – not actual prices</span> Each model re-estimated on all 215 months.', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 2])
    H = c1.radio("Forecast horizon", [6, 12], index=1, horizontal=True, format_func=lambda h: f"Next {h} months")
    others = c2.checkbox("Compare with the other two finalists", value=False)
    fut = future.head(H)
    hist = prices[prices.date >= prices.date.max() - pd.DateOffset(months=35)]
    fig = go.Figure()
    fig.add_vrect(x0=fut.date.min() - pd.Timedelta(days=15), x1=fut.date.max() + pd.Timedelta(days=15), fillcolor=FC, opacity=1,
                  layer="below", line_width=0, annotation_text="FORECAST", annotation_position="top left",
                  annotation_font=dict(color="#c23d00", size=13))
    fig.add_trace(go.Scatter(x=hist.date, y=hist.price, name="Actual price", mode="lines", line=dict(color=ACT, width=2.4),
                             hovertemplate="Actual %{y:,.2f}<extra></extra>"))
    for m in (RANKED if others else [BEST]):
        xs = ([prices.date.iloc[-1]] if m == BEST else []) + list(fut.date)
        ys = ([prices.price.iloc[-1]] if m == BEST else []) + list(fut[m])
        fig.add_trace(go.Scatter(x=xs, y=ys, name=f"{m} (forecast)", mode="lines+markers",
                                 line=dict(color=COLOR[m], width=2.6 if m == BEST else 1.8, dash="dash"), marker=dict(size=8 if m == BEST else 6),
                                 hovertemplate=f"{m} " + "%{y:,.2f}<extra></extra>"))
    st.plotly_chart(lay(fig, 430), use_container_width=True)
    show = RANKED if others else [BEST]
    ft = pd.DataFrame({"Month": fut.date.dt.strftime("%b %Y"), **{f"{m} (sen/kg)": [r2(x) for x in fut[m]] for m in show}})
    a, bcol = st.columns([3, 2])
    with a:
        st.dataframe(ft, hide_index=True, use_container_width=True)
        st.download_button("Download forecasts (CSV)", ft.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"smr_cv_forecast_{H}m.csv", mime="text/csv")
    with bcol:
        f = fut[BEST]
        st.info(f"**{BEST}** expects SMR CV prices of about **{r2(f.iloc[0])} sen/kg** in {fmt_m(fut.date.iloc[0])}, settling near "
                f"**{r2(f.iloc[-1])} sen/kg** by {fmt_m(fut.date.iloc[-1])}, close to the latest actual price of {r2(last.price)} sen/kg.\n\n"
                f"ARIMA(1,1,0) rises gradually to {r2(fut['ARIMA(1,1,0)'].iloc[-1])} sen/kg, while the linear trend stays near "
                f"{r2(fut['Linear Trend Regression'].iloc[-1])} sen/kg because it is pulled down by the low prices of 2014–2023.")


# ====================================================================== TAB 4 model lab
def ma_rec(s, k, h):
    buf = list(s[-k:]); out = []
    for _ in range(h):
        f = float(np.mean(buf[-k:])); out.append(f); buf.append(f)
    return np.array(out)


def ma_auto(s):
    mse = {k: np.mean([(s[t] - np.mean(s[t - k:t])) ** 2 for t in range(k, len(s))]) for k in range(2, 13)}
    return min(mse, key=mse.get)


def ses(s, a):
    L, se = s[0], 0.0
    for v in s[1:]:
        se += (v - L) ** 2; L = a * v + (1 - a) * L
    return L, se / (len(s) - 1)


def ses_auto(s):
    grid = np.arange(1, 1000) / 1000
    return float(grid[int(np.argmin([ses(s, a)[1] for a in grid]))])


def reg_X(t, mo, seas):
    X = [np.ones(len(t)), np.asarray(t, float)]
    if seas: X += [(np.asarray(mo) == j).astype(float) for j in range(1, 12)]
    return np.column_stack(X)


def ar_fit(s, p, c):
    W = np.diff(s)
    X = np.column_stack(([np.ones(len(W) - p)] if c else []) + [W[p - 1 - j:len(W) - 1 - j] for j in range(p)])
    b = np.linalg.lstsq(X, W[p:], rcond=None)[0]
    return b, W


def ar_fc(s, b, W, p, c, h):
    W = list(W); Y = s[-1]; out = []
    for _ in range(h):
        w = (b[0] if c else 0) + sum(b[(1 if c else 0) + j] * W[-1 - j] for j in range(p)); W.append(w); Y += w; out.append(Y)
    return np.array(out)


def accm(a, f):
    e = a - f
    return dict(MAE=np.mean(np.abs(e)), MSE=np.mean(e ** 2), RMSE=np.sqrt(np.mean(e ** 2)), MAPE=np.mean(np.abs(e) / a) * 100)


MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "MAC": 3, "APR": 4, "MAY": 5, "MEI": 5, "JUN": 6, "JUL": 7, "AUG": 8, "OGO": 8,
          "SEP": 9, "OCT": 10, "OKT": 10, "NOV": 11, "DEC": 12, "DIS": 12}


def to_month(v):
    if isinstance(v, (int, float)) and not pd.isna(v) and 1 <= v <= 12: return int(v)
    if isinstance(v, str):
        t = v.strip().upper(); return MONTHS.get(t) or MONTHS.get(t[:3]) or (int(t) if t.isdigit() and 1 <= int(t) <= 12 else None)
    return None


def parse_frame(raw):
    """raw: DataFrame read with header=None. Returns (series dict per price column, how dates were built)."""
    hdr = 0
    for i in range(min(30, len(raw))):
        if sum(isinstance(c, str) and c.strip() != "" and not c.strip().replace(".", "").isdigit() for c in raw.iloc[i]) >= 2:
            hdr = i; break
    head = [str(c).strip() if pd.notna(c) else f"Column {j+1}" for j, c in enumerate(raw.iloc[hdr])]
    body = raw.iloc[hdr + 1:].reset_index(drop=True)
    low = [h.lower() for h in head]
    yc = next((j for j, h in enumerate(low) if any(w in h for w in ["tahun", "year"])), None)
    mc = next((j for j, h in enumerate(low) if any(w in h for w in ["bulan", "month"])), None)
    dc = next((j for j, h in enumerate(low) if any(w in h for w in ["date", "tarikh", "period"])), None)
    if yc is not None and mc is not None:
        y = pd.to_numeric(body[yc], errors="coerce"); m = body[mc].map(to_month)
        ok = y.notna() & m.notna()
        dates = pd.Series(pd.NaT, index=body.index)
        dates[ok] = pd.to_datetime(dict(year=y[ok].astype(int), month=m[ok].astype(int), day=1))
        how = f"{head[yc]} + {head[mc]}"
    elif dc is not None:
        dates = pd.to_datetime(body[dc], errors="coerce").dt.to_period("M").dt.to_timestamp(); how = head[dc]
    else:
        return {}, None
    out = {}
    for j, h in enumerate(head):
        if j in (yc, mc, dc): continue
        v = pd.to_numeric(body[j], errors="coerce")
        s = pd.DataFrame({"date": dates, "v": v}).dropna()
        s = s[s.v > 0].drop_duplicates("date", keep="last").sort_values("date")
        if len(s) >= 36: out[h] = s.reset_index(drop=True)
    return out, how


with tabs[4]:
    st.markdown("Load a raw price file (for example the LGM Excel file), choose the price column and the training share, and "
                "adjust each model. All six methods are refitted here and go through the same **topic → finalist → best** steps. "
                "The file is only used in this session.")
    up = st.file_uploader("Excel (.xlsx) or CSV file", type=["xlsx", "csv"])
    series, src = {"SMR/CV": prices.rename(columns={"price": "v"})[["date", "v"]]}, "built-in SMR CV data (215 months)"
    if up is not None:
        try:
            if up.name.lower().endswith(".csv"):
                sheets = {"CSV": pd.read_csv(up, header=None)}
            else:
                sheets = pd.read_excel(io.BytesIO(up.getvalue()), sheet_name=None, header=None)
            parsed = {nm: parse_frame(df) for nm, df in sheets.items()}
            usable = [nm for nm, (sr, how) in parsed.items() if sr]
            if not usable:
                st.error("No sheet with a year/month (or date) column and at least 36 monthly prices was found.")
            else:
                sh = st.selectbox("Sheet", usable) if len(usable) > 1 else usable[0]
                series, how = parsed[sh]
                src = f"{up.name} – sheet “{sh}”, dates from {how}"
        except Exception as e:      # noqa: BLE001
            st.error(f"Could not read this file: {e}")
    names = list(series)
    c = st.columns(4)
    col = c[0].selectbox("Price column", names, index=next((i for i, n in enumerate(names) if "cv" in n.lower()), 0))
    S = series[col]
    pct = c[1].slider("Training share (%)", 60, 90, 80)
    kch = c[2].selectbox("Moving Average k", ["Auto (lowest training MSE)"] + list(range(2, 13)))
    auto_a = c[3].checkbox("Auto α (lowest training MSE)", value=True)
    c = st.columns(4)
    a_man = c[0].slider("Smoothing α", 0.01, 1.00, 0.50, 0.01, disabled=auto_a)
    p = c[1].selectbox("ARIMA(p,1,0): p", [1, 2, 3])
    const = c[2].checkbox("ARIMA constant", value=True)

    y = S.v.values.astype(float); n = len(y); ntr = int(round(n * pct / 100)); nte = n - ntr; Hf = 12
    gaps = int((S.date.diff().dt.days.dropna() > 31).sum())
    st.caption(f"Data: {src} · column **{col}** · {fmt_m(S.date.iloc[0])} – {fmt_m(S.date.iloc[-1])} ({n} months) · "
               f"training {ntr} ({fmt_m(S.date.iloc[0])} – {fmt_m(S.date.iloc[ntr-1])}) · test {nte} "
               f"({fmt_m(S.date.iloc[ntr])} – {fmt_m(S.date.iloc[-1])})" + (f" · ⚠️ {gaps} gap(s) in months" if gaps else ""))
    ytr, yte = y[:ntr], y[ntr:]
    t_all = np.arange(1, n + 1); mo = S.date.dt.month.values
    fdates = pd.date_range(S.date.iloc[-1] + pd.offsets.MonthBegin(1), periods=Hf, freq="MS")
    tf = np.arange(n + 1, n + Hf + 1); mf = fdates.month.values
    k = ma_auto(ytr) if isinstance(kch, str) else int(kch)
    al = ses_auto(ytr) if auto_a else float(a_man)
    L = []
    L.append(("Topic 3", "Naïve", "last value held", np.repeat(ytr[-1], nte), np.repeat(y[-1], Hf)))
    L.append(("Topic 3", f"Moving Average (k={k})", f"k = {k}{' (auto)' if isinstance(kch, str) else ''}", ma_rec(ytr, k, nte), ma_rec(y, k, Hf)))
    L.append(("Topic 3", f"Single Exponential Smoothing (α={al:.3f})", f"α = {al:.3f}{' (auto)' if auto_a else ''}",
              np.repeat(ses(ytr, al)[0], nte), np.repeat(ses(y, al)[0], Hf)))
    for nm, seas in [("Linear Trend Regression", False), ("Seasonal Dummy Regression", True)]:
        b1 = np.linalg.lstsq(reg_X(t_all[:ntr], mo[:ntr], seas), ytr, rcond=None)[0]
        b2 = np.linalg.lstsq(reg_X(t_all, mo, seas), y, rcond=None)[0]
        spec = f"ŷ = {b1[0]:.2f} {'−' if b1[1] < 0 else '+'} {abs(b1[1]):.4f}t" if not seas else "trend + 11 month dummies"
        L.append(("Topic 4", nm, spec, reg_X(t_all[ntr:], mo[ntr:], seas) @ b1, reg_X(tf, mf, seas) @ b2))
    b1, W1 = ar_fit(ytr, p, const); b2, W2 = ar_fit(y, p, const)
    L.append(("Topic 5", f"ARIMA({p},1,0)", ("constant, " if const else "no constant, ") +
              ", ".join(f"φ{j+1} = {v:.4f}" for j, v in enumerate(b1[1 if const else 0:])),
              ar_fc(ytr, b1, W1, p, const, nte), ar_fc(y, b2, W2, p, const, Hf)))
    res = pd.DataFrame([dict(Topic=t, Model=m, Settings=s, **accm(yte, f)) for t, m, s, f, _ in L])
    wins = res.loc[res.groupby("Topic").MAPE.idxmin()].sort_values("MAPE")
    best = wins.iloc[0]
    res["Step 2"] = np.where(res.index.isin(wins.index), "topic winner", "")
    res.loc[best.name, "Step 2"] = "BEST MODEL"

    st.markdown(f"#### Result: **{best.Model}** ({best.Topic}) is the best model · test MAPE {best.MAPE:.2f}%")
    st.markdown("Topic winners → " + " · ".join(f"{r.Topic}: **{r.Model}** ({r.MAPE:.2f}%)" for r in wins.itertuples()))
    show_all = st.toggle("Chart all six methods (otherwise topic winners only)", value=False)
    cmap = {"Topic 3": ["#6a4ce2", "#ff4f00", "#b07d00"], "Topic 4": ["#257de0", "#c2417a"], "Topic 5": ["#008f72"]}
    cidx = {}
    fig = go.Figure()
    from_i = max(0, ntr - 24)
    fig.add_vrect(x0=S.date.iloc[ntr], x1=S.date.iloc[-1], fillcolor=SOFT, opacity=1, layer="below", line_width=0,
                  annotation_text="Test", annotation_position="top left")
    fig.add_vrect(x0=fdates[0], x1=fdates[-1], fillcolor=FC, opacity=1, layer="below", line_width=0,
                  annotation_text="FORECAST", annotation_position="top left", annotation_font=dict(color="#c23d00"))
    fig.add_trace(go.Scatter(x=S.date.iloc[from_i:], y=y[from_i:], name="Actual price", mode="lines", line=dict(color=ACT, width=2.4)))
    for i, (t, m, s, f, fu) in enumerate(L):
        clr = cmap[t][cidx.setdefault(t, 0)]; cidx[t] += 1
        if show_all or i in wins.index:
            fig.add_trace(go.Scatter(x=S.date.iloc[ntr:], y=f, name=m + " (test)", mode="lines",
                                     line=dict(color=clr, width=2.6 if i == best.name else 1.8, dash="dash")))
        if i == best.name:
            fig.add_trace(go.Scatter(x=[S.date.iloc[-1], *fdates], y=[y[-1], *fu], name=m + " (forecast)", mode="lines+markers",
                                     line=dict(color=clr, width=2.6, dash="dot"), marker=dict(size=6)))
    st.plotly_chart(lay(fig, 440), use_container_width=True)
    st.dataframe(res.sort_values("MAPE").style.format({x: "{:,.4f}" for x in M4})
                 .apply(lambda r: ["background-color:#fff1ea" if r["Step 2"] == "BEST MODEL" else "" for _ in r], axis=1),
                 hide_index=True, use_container_width=True)
    st.caption("Topic winner = lowest test MAPE within the topic; best model = lowest MAPE among the topic winners. Future forecasts refit "
               "each method on the whole series with the same settings. ARIMA here uses conditional least squares, so it can differ "
               "slightly from SAS maximum likelihood.")

st.divider()
st.caption("Source: Malaysian Rubber Board (LGM), monthly average SMR CV prices. Models and accuracy measures from the Group 5 report "
           "(Table 3.7.1). Forecasts are model estimates, not actual prices.")
