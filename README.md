# 🏡 Hyderabad Real Estate Price Prediction & Market Intelligence

An end-to-end Machine Learning web application that predicts residential property valuations across **Hyderabad** (in ₹ Lakhs / Crores), compares similar nearby properties, estimates rental yield and home-loan affordability, and exports a downloadable **PDF Property Valuation Report**.

> **Live Demo:** *(Add your Streamlit Cloud URL here after deploying, e.g., `https://your-app-name.streamlit.app`)*

---

## ✨ Key Features

1. **Interactive Property Valuation (XGBoost Regressor)**
   - Predicts property prices in **₹ Lakhs / Crores** and **₹ per sq. ft.** based on locality, property type (`Apartment`, `Villa`, `Independent House`, `Plot`), bedrooms (BHK), building status, and square footage.
   - Uses a Streamlit form (`st.form`) so valuations update cleanly when you click **Calculate Property Valuation**.

2. **Nearby Property Comparison**
   - Automatically retrieves the **4 closest unique listings** in the same locality matched by property type, BHK, and square footage.
   - Displays price differences relative to your predicted valuation alongside a full comparable listings table.

3. **Locality Market Insights**
   - Interactive bar chart comparing the average property price of the selected locality against major Hyderabad hubs (`Gachibowli`, `Kondapur`, `Kukatpally`, `Tellapur`, `Manikonda`, `Miyapur`).

4. **Investment & Affordability Insights**
   - **Rental Estimates:** Monthly rent, annual rental yield (%), and yearly rental return based on property category.
   - **Affordability Analysis:** 20% down payment estimate, monthly home-loan EMI (80% LTV at 8.5% p.a. over 20 years), recommended minimum monthly household income (40% EMI-to-income ratio), and market segment tier.

5. **Downloadable PDF Valuation Report**
   - One-click export of a formatted multi-section PDF report (`Hyderabad_Valuation_<Locality>.pdf`) generated using `reportlab`, containing property details, predicted price, comparable properties, locality stats, investment metrics, and model details.

---

## 🧠 Machine Learning Pipeline

- **Dataset:** `hyderabad_housing.csv` (3,660 real Hyderabad property listings; 3,589 records after cleaning).
- **Data Cleaning & Feature Engineering:**
  - Standardized string fields and parsed numeric `area_insqft`, `rate_persqft`, and `price(L)` columns.
  - Extracted **BHK count** and **Property Type** from listing titles using regular expressions (`re`).
  - Filtered extreme anomalies (`200 <= area_insqft <= 15,000` and `5 <= price(L) <= 2,500`).
  - Grouped rare localities (`< 8` listings) into `Other`, retaining **96 primary Hyderabad localities**.
- **Encoding & Split:** One-Hot Encoding (`pd.get_dummies(..., drop_first=True)`) producing 104 features, split **80% training / 20% testing** (`random_state=42`).
- **Model & Evaluation:** `XGBRegressor` (`n_estimators=180`, `learning_rate=0.08`, `max_depth=6`), evaluated live on the held-out test set using **$R^2$ Score** and **Mean Absolute Error (MAE)**.

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Visualization:** Matplotlib, Seaborn
- **Web Framework & PDF Export:** Streamlit, ReportLab

---

## 📁 Project Structure

```text
RealEstate/
├── index.py                # Main Streamlit application, ML pipeline & PDF generator
├── hyderabad_housing.csv   # Hyderabad real estate listings dataset
├── requirements.txt        # Python dependencies for local setup & cloud deployment
├── README.md               # Project documentation
└── .gitignore              # Git ignore rules
```

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/hyderabad-real-estate-prediction.git
   cd hyderabad-real-estate-prediction
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run index.py
   ```

4. **Open in your browser:**
   The app will launch automatically at `http://localhost:8501`.

---

## ☁️ Deployment (Streamlit Community Cloud)

1. Push this repository to a public GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with GitHub.
3. Click **Create app**, select your repository, set **Branch** to `main` and **Main file path** to `index.py`, and click **Deploy**.

---

## 👩‍💻 Author

**Sindhu Bandari**  
B.Tech in Information Technology  
[Email](mailto:sindhubandari546@gmail.com)
