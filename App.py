import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# --- PAGE CONFIG ---
st.set_page_config(page_title="Portfolio Backtester", layout="wide")
st.title("📊 Global Asset Allocation Backtester")
st.write("Simulate future portfolio paths using asset allocation historical data and Monte Carlo sampling.")

# --- PRE-CONFIGURED FUND METRICS ---
# Historical global market data framework (approx. long-term nominal figures)
FUND_DATA = {
    "Custom (Manual Input)": {"return": 7.0, "volatility": 15.0, "desc": "Manually set your expected parameters below."},
    "Global Equity Fund (Dimensional/MSCI ACWI)": {"return": 8.5, "volatility": 16.5, "desc": "Broadly diversified global equities, factor-tilted toward size, value, and profitability."},
    "S&P 500 Index ETF (e.g., IVV / VOO)": {"return": 10.2, "volatility": 17.5, "desc": "Top 500 large-cap US companies. High historical returns with higher US concentration risk."},
    "Conservative Fixed Income Fund": {"return": 4.5, "volatility": 5.5, "desc": "Global investment-grade bonds focused on capital preservation and steady yield."},
    "Balanced 60/40 Portfolio": {"return": 7.0, "volatility": 11.0, "desc": "Classic multi-asset mix: 60% Global Equities, 40% Global Bonds."}
}

# --- SIDEBAR INPUTS ---
st.sidebar.header("🛠️ 1. Asset Selection")
selected_fund = st.sidebar.selectbox("Choose a Fund / Strategy", list(FUND_DATA.keys()))

st.sidebar.markdown(f"*Strategy Info:* {FUND_DATA[selected_fund]['desc']}")

# If Custom is selected, show adjustable sliders, otherwise pre-populate from fund dictionary
if selected_fund == "Custom (Manual Input)":
    avg_return_pct = st.sidebar.slider("Expected Annual Return (%)", min_value=-5.0, max_value=25.0, value=7.0, step=0.5)
    volatility_pct = st.sidebar.slider("Annual Volatility / Std Dev (%)", min_value=0.0, max_value=40.0, value=15.0, step=0.5)
else:
    avg_return_pct = FUND_DATA[selected_fund]["return"]
    volatility_pct = FUND_DATA[selected_fund]["volatility"]
    st.sidebar.disabled_slider = st.sidebar.slider("Expected Annual Return (%)", min_value=-5.0, max_value=25.0, value=avg_return_pct, disabled=True)
    st.sidebar.disabled_vol = st.sidebar.slider("Annual Volatility (%)", min_value=0.0, max_value=40.0, value=volatility_pct, disabled=True)

st.sidebar.header("💰 2. Capital & Contributions")
starting_balance = st.sidebar.number_input("Starting Balance ($)", min_value=0, value=10000, step=1000)
monthly_contribution = st.sidebar.number_input("Regular Monthly Contribution ($)", min_value=0, value=1000, step=100)
time_horizon = st.sidebar.slider("Time Horizon (Years)", min_value=1, max_value=50, value=20)

st.sidebar.header("🎈 3. Inflation Adjustment")
adjust_inflation = st.sidebar.checkbox("Show Values in Real Purchasing Power", value=True)
inflation_rate = st.sidebar.slider("Assumed Inflation Rate (%)", min_value=0.0, max_value=10.0, value=2.5, step=0.1) if adjust_inflation else 0.0

# --- SIMULATION ENGINE ---
# Switch to a monthly timeline array
months_total = time_horizon * 12
months_axis = np.arange(0, months_total + 1)
years_axis = months_axis / 12

# Convert annual metrics to monthly parameters
# Monthly return compounding rate conversion
monthly_mu = (1 + (avg_return_pct / 100))**(1/12) - 1
monthly_sigma = (volatility_pct / 100) / np.sqrt(12)
monthly_inflation = (1 + (inflation_rate / 100))**(1/12) - 1 if adjust_inflation else 0.0

num_simulations = 1000
sim_results = np.zeros((months_total + 1, num_simulations))
sim_results[0, :] = starting_balance

for t in range(1, months_total + 1):
    # Sample random monthly returns
    random_returns = np.random.normal(monthly_mu, monthly_sigma, num_simulations)
    
    # Compound formula: (Previous Balance + Monthly Deposit) * (1 + Random Monthly Return)
    nominal_value = (sim_results[t-1, :] + monthly_contribution) * (1 + random_returns)
    
    # Strip away purchasing power over time if inflation adjustment toggle is active
    if adjust_inflation:
        sim_results[t, :] = nominal_value / (1 + monthly_inflation)**t
    else:
        sim_results[t, :] = nominal_value

# Extract targeted boundaries
p10 = np.percentile(sim_results, 10, axis=1)
p50 = np.percentile(sim_results, 50, axis=1)
p90 = np.percentile(sim_results, 90, axis=1)

# --- VISUALIZATIONS ---
col1, col2 = st.columns([2, 1])
currency_label = "Real Value (Adjusted for Inflation)" if adjust_inflation else "Nominal Value (Unadjusted)"

with col1:
    st.subheader(f"Expected Wealth Paths ({currency_label})")
    
    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(x=years_axis, y=p90, name="90th Percentile (Optimistic)", line=dict(color='rgba(40, 167, 69, 0.8)', width=2)))
    fig_line.add_trace(go.Scatter(x=years_axis, y=p50, name="50th Percentile (Median Expected)", line=dict(color='rgba(0, 123, 255, 1)', width=3)))
    fig_line.add_trace(go.Scatter(x=years_axis, y=p10, name="10th Percentile (Conservative Downside)", line=dict(color='rgba(220, 53, 69, 0.8)', width=2)))
    
    fig_line.update_layout(
        xaxis_title="Timeline (Years)",
        yaxis_title="Portfolio Value ($)",
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_line, use_container_width=True)

with col2:
    st.subheader(f"Ending Range at Year {time_horizon}")
    ending_balances = sim_results[-1, :]
    
    fig_box = go.Figure()
    fig_box.add_trace(go.Box(
        y=ending_balances,
        name="Final Value",
        boxpoints=False,
        marker_color='rgba(0, 123, 255, 0.7)'
    ))
    
    fig_box.update_layout(
        yaxis_title="Final Value ($)",
        template="plotly_white",
        xaxis_showticklabels=False
    )
    st.plotly_chart(fig_box, use_container_width=True)

# --- SUMMARY METRICS ---
st.divider()
st.subheader(f"Summary Results at Year {time_horizon} ({currency_label})")
m1, m2, m3 = st.columns(3)
m1.metric("Conservative (10th Pct)", f"${p10[-1]:,.0f}")
m2.metric("Median Expected (50th Pct)", f"${p50[-1]:,.0f}")
m3.metric("Optimistic (90th Pct)", f"${p90[-1]:,.0f}")
