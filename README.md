# SMR CV Rubber Price Forecasting Dashboard

SQQSK3163 Forecasting Methods · Group 5 · Python Streamlit

An interactive dashboard for monthly Standard Malaysian Rubber – Constant Viscosity (SMR CV) prices from the
Malaysian Rubber Board (LGM), Jan 2009 – Nov 2026 (215 months, sen/kg). It follows the group's model selection:

1. **Methods in each topic** – Topic 3: Naïve, Moving Average, Single Exponential Smoothing ·
   Topic 4: Linear Trend, Seasonal Dummy regression · Topic 5: four ARIMA candidates.
2. **Best of each topic** – Moving Average (k=2), Linear Trend Regression, ARIMA(1,1,0).
3. **Best model** – the three finalists compared on the 43 test months: **Moving Average (k=2)**.

Also included: historical price chart with date filter, actual-vs-forecast charts, accuracy comparison (MAE, MSE, RMSE,
MAPE), 6/12-month forecasts labelled as forecasts, key findings and limitations, and a Model lab for uploading raw data.

---

## Step-by-step: put the dashboard online (free)

### Part 1 – Upload to GitHub
1. Go to **https://github.com** and create a free account (or sign in).
2. Click **+** (top right) → **New repository**.
   - Repository name: `smr-cv-dashboard`
   - Choose **Public**
   - Click **Create repository**.
3. On the next page click the link **"uploading an existing file"**.
4. Open the unzipped folder **SMR_CV_Dashboard_Upload** on your computer, select **everything inside it** and drag it into
   the GitHub page:
   - `app.py`
   - `requirements.txt`
   - `README.md`
   - the `data` folder (5 files)
   - the `.streamlit` folder (colour theme – optional; on a Mac it may be hidden, press Cmd + Shift + . to show it)
5. Wait until all files are listed, then click **Commit changes**.
6. Check the repository shows `app.py`, `requirements.txt`, `README.md` and a `data` folder.

### Part 2 – Deploy on Streamlit Community Cloud
1. Go to **https://share.streamlit.io** and sign in with **GitHub**. Click **Authorize streamlit** if asked.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Fill in:
   - Repository: `your-github-username/smr-cv-dashboard`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL: choose a name, e.g. `smr-cv-group5`
   - (Optional) Advanced settings → Python version 3.11
4. Click **Deploy** and wait 1–3 minutes.
5. Your dashboard opens at a link like **https://smr-cv-group5.streamlit.app** – this is the link to submit.

### Part 3 – Check before submitting
- Open every tab: Overview, ① Methods in each topic, ② Best of each topic → best model, ③ Forecasts, 🧪 Model lab.
- Move the date slider, switch the forecast horizon between 6 and 12 months.
- Take screenshots for Section 4.0 of the report.
- Free apps sleep when unused: open the link shortly before submitting or presenting; if you see "wake up", click it and wait.

---

## Run on your own computer instead (optional)
1. Install Python 3.9+ from https://www.python.org (Windows: tick **Add Python to PATH**).
2. Open a terminal in this folder and run:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. The dashboard opens at http://localhost:8501.

## Files
| File | Purpose |
|---|---|
| `app.py` | The dashboard (Python Streamlit) |
| `requirements.txt` | Packages Streamlit Cloud installs |
| `.streamlit/config.toml` | Colour theme |
| `data/prices.csv` | 215 monthly SMR CV prices |
| `data/test_forecasts.csv` | Forecasts of all six methods for the 43 test months |
| `data/future_forecasts.csv` | Forecasts for Dec 2026 – Nov 2027 |
| `data/accuracy.csv` | MAE, MSE, RMSE, MAPE (report Table 3.7.1) |
| `data/details.json` | Topic winners and selection details |
