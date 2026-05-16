# IPO Predictor 🚀

A comprehensive, full-stack machine learning application designed to predict the listing day performance of Indian Mainboard Initial Public Offerings (IPOs). 

Built with React (Vite), Flask, XGBoost, and Python, this application processes over 200 historically verified IPOs to provide data-driven insights, live predictions, and Telegram alerts.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![React](https://img.shields.io/badge/react-18.0%2B-blue)

---

## 🎯 Features

*   **Live Predictor:** Input current market metrics (Issue Price, Issue Size, Subscription Rates, and Grey Market Premium) to instantly receive a predicted listing price and categorical performance rating (Strong Gain, Flat, Loss).
*   **SHAP Analysis:** Understand *why* the model made its prediction through dynamically generated feature importance charts.
*   **Historical Dashboard:** Explore a clean, searchable dataset of 200 real, verified Indian Mainboard IPOs from 2014-2024.
*   **Dual-Model Architecture:** Intelligently switches between a "Basic" model (using only subscription and structural data) and a "Full" model (incorporating live GMP) based on your inputs.
*   **Telegram Bot Integration:** Get instant IPO predictions pushed directly to your mobile phone via Telegram.

---

## 🏗️ Architecture

*   **Frontend:** React, Vite, Recharts, Tailwind/CSS modules.
*   **Backend API:** Flask (Python), Pandas, Numpy.
*   **Machine Learning:** Scikit-Learn, XGBoost (Regressor and Classifier).
*   **Data Pipeline:** Custom web scraping tools (Playwright/BeautifulSoup) capturing raw market data from BSE/NSE historical archives.

---

## 🚀 Quickstart Guide

To run this application locally, you will need to start both the Python backend and the React frontend.

### 1. Backend Setup (Flask API)

Open your terminal and run the following commands:

```bash
# Navigate to the project root
cd ipo_predictor

# Create and activate a virtual environment (if not already done)
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the Flask backend server
python app.py
```
*The backend will now be running on `http://127.0.0.1:5000`*

### 2. Frontend Setup (React/Vite)

Open a **new** terminal window:

```bash
# Navigate to the frontend directory
cd ipo_predictor/frontend

# Install node dependencies
npm install

# Start the Vite development server
npm run dev
```
*The frontend will now be running on `http://localhost:5173`. Open this URL in your browser.*

### 3. Telegram Bot (Optional)

If you wish to use the Telegram Bot, create a `.env` file in the project root containing your `TELEGRAM_BOT_TOKEN` and run:

```bash
# In a new terminal, ensure the virtual environment is activated
source venv/bin/activate
python telegram_bot.py
```

---

## 📖 How to Use the Application

This tool is designed for retail investors and data analysts looking to gauge the market sentiment and listing day potential of upcoming IPOs.

### 1. The Dashboard (Overview)
The home screen provides a macro-level view of the historical IPO landscape. It displays key metrics such as the total number of IPOs tracked, the historical average listing return, and the percentage of IPOs that closed positive on their listing day.

### 2. The Live Predictor
This is the core of the application. When a new IPO is announced, you can enter its metrics here:
*   **Issue Price:** The price per share the company is asking for.
*   **Issue Size (Cr):** The total amount of money the company is raising.
*   **Subscription (x):** How many times the IPO was oversubscribed by the public.
*   **GMP (₹):** The current Grey Market Premium (optional, but highly recommended for accuracy).

**What the Output Means:**
*   **Predicted Return / Price:** The exact estimated price the stock will list at.
*   **Recommendation:** A risk-adjusted tag (e.g., "Apply with Caution", "Strong Buy").
*   **Feature Impact (SHAP Chart):** The bar chart explains the prediction. Red bars indicate factors that pushed the price prediction higher (e.g., high GMP or massive oversubscription). Blue bars indicate factors dragging the price down (e.g., an overly large issue size).

### 3. The Historical Data Explorer
Navigate here to view the master dataset used to train the model. You can search for specific companies (e.g., "Zomato", "Nykaa") to see their historical issue price compared to their actual listing day gains. This is a great tool for backtesting your own hypotheses against real market data.

---

## ⚠️ Disclaimer

**This software is for educational and research purposes only.** Machine learning models are inherently probabilistic and cannot account for sudden macroeconomic shocks, geopolitical events, or sudden shifts in market sentiment. Predictions made by this application do not constitute financial advice. Always consult with a certified financial advisor before making investment decisions in the stock market.

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
