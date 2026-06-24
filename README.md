# 🛒 Shopper Spectrum: Customer Segmentation and Product Recommendations in E-Commerce

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📌 Project Overview

The global e-commerce industry generates vast amounts of transaction data daily. This project analyzes a UK-based online retailer's transactional data to:

- **Segment customers** using RFM (Recency, Frequency, Monetary) analysis and KMeans Clustering
- **Recommend products** using Item-Based Collaborative Filtering with Cosine Similarity
- **Deploy** both features as an interactive two-tab Streamlit web application

---

## 📁 Folder Structure

```
UCI Online Retail/
│
├── App/
│   ├── Streamlite.py               ← Main Streamlit application
│   └── requirements.txt            ← Python dependencies
│
├── data/
│   └── online_retail.csv           ← Raw dataset (UCI Online Retail)
│
├── models/
│   ├── scaler.pkl                  ← StandardScaler fitted on log-transformed RFM
│   ├── kmeans_model.pkl            ← Trained KMeans model (k=4)
│   ├── cluster_label_map.pkl       ← Dict mapping cluster int → segment label
│   ├── item_similarity.pkl         ← Item-item cosine similarity sparse matrix
│   ├── product_idx.pkl             ← Dict: product Description → matrix index
│   ├── idx_to_product.pkl          ← Dict: matrix index → product Description
│   └── product_list.pkl            ← Sorted list of all product names
│
├── notebooks/
│   └── online_retail.ipynb         ← Full analysis notebook
│
└── README.md                       ← You are here
```

---

## 📊 Dataset

- **Source:** UCI Machine Learning Repository — Online Retail Dataset
- **File:** `data/online_retail.csv`
- **Period:** December 2022 – December 2023
- **Raw Records:** 541,909 rows
- **After Cleaning:** 392,692 rows

| Column | Description |
|---|---|
| InvoiceNo | Transaction number |
| StockCode | Unique product/item code |
| Description | Name of the product |
| Quantity | Number of products purchased |
| InvoiceDate | Date and time of transaction |
| UnitPrice | Price per product (£) |
| CustomerID | Unique identifier for each customer |
| Country | Country where the customer is based |

---

## 🔧 Project Workflow

### Step 1 — Data Loading
```python
df = pd.read_csv(r'C:\Users\sahat\OneDrive\Desktop\UCI Online Retail\data\online_retail.csv')
```

---

### Step 2 — Data Preprocessing

```python
# Remove missing CustomerID
df_clean = df.dropna(subset=['CustomerID']).copy()

# Exclude cancelled invoices (InvoiceNo starting with 'C')
df_clean = df_clean[~df_clean['InvoiceNo'].astype(str).str.startswith('C')]

# Remove non-positive Quantity and UnitPrice
df_clean = df_clean[(df_clean['Quantity'] > 0) & (df_clean['UnitPrice'] > 0)]

# Drop duplicates
df_clean = df_clean.drop_duplicates()

# Fix data types
df_clean['CustomerID'] = df_clean['CustomerID'].astype(int).astype(str)
df_clean['InvoiceNo']  = df_clean['InvoiceNo'].astype(str)
df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'], errors='coerce')

# Derived column
df_clean['Total_Price'] = df_clean['Quantity'] * df_clean['UnitPrice']
```

**Cleaning Results:**

| Step | Records |
|---|---|
| Raw dataset | 541,909 |
| After removing null CustomerID | 406,829 |
| After removing cancellations | 397,924 |
| After removing non-positive Qty/Price | 397,884 |
| After dropping duplicates | 392,692 |

---

### Step 3 — Exploratory Data Analysis (EDA)

#### 3.1 Transaction Volume by Country
- UK accounts for **88.9%** of all transactions
- Germany, France, and EIRE are the top non-UK markets

#### 3.2 Top Selling Products
- Analysed using `Total_Price` for revenue and `Quantity` for volume
- Top products by quantity differ significantly from top products by revenue

#### 3.3 Purchase Trends Over Time
- Monthly revenue and order count using `df_clean['InvoiceDate'].dt.to_period('M')`
- Clear Q4 seasonal uplift driven by holiday gifting

#### 3.4 Monetary Distribution
- Invoice totals and customer spend distributions using `Total_Price`
- Both are heavily right-skewed with median well below mean

#### 3.5 Univariate Analysis
- Histograms and boxplots for `Quantity`, `UnitPrice`, `Total_Price` (trimmed at 99th percentile)
- Orders per customer (median = 2) — long-tail distribution
- RFM raw vs log-transformed: Frequency skew drops from 12.07 → ~0.3

#### 3.6 Bivariate Analysis
- Country vs Total Revenue & Average Order Value
- Day × Hour purchase heatmap — peak Mon–Thu, 10 AM–3 PM (B2B buyer behaviour)
- Quantity vs UnitPrice scatter (n=5,000 sample)
- Basket size (unique products per order) vs Order Value
- RFM boxplots by customer segment

#### 3.7 Correlation Analysis
- Pearson correlation: `Quantity`, `UnitPrice`, `Total_Price` (raw and log)
- Spearman correlation between RFM features with significance stars
- Pairplot of log-RFM coloured by segment

---

### Step 4 — RFM Feature Engineering

```python
snapshot_Date = df_clean['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df_clean.groupby('CustomerID').agg(
    Recency  = ('InvoiceDate', lambda x: (snapshot_Date - x.max()).days),
    Frequency= ('InvoiceNo',   'nunique'),
    Monetary = ('Total_Price', 'sum')
).reset_index()
```

| Feature | Definition |
|---|---|
| Recency | Days since last purchase (snapshot_Date = 2023-12-10) |
| Frequency | Number of unique invoices per customer |
| Monetary | Sum of `Total_Price` per customer |

---

### Step 5 — KMeans Clustering

```python
# Log-transform to reduce skew
rfm_log = rfm.copy()
rfm_log['Recency']   = np.log1p(rfm['Recency'])
rfm_log['Frequency'] = np.log1p(rfm['Frequency'])
rfm_log['Monetary']  = np.log1p(rfm['Monetary'])

# Standardise
scaler     = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_log[['Recency', 'Frequency', 'Monetary']])

# Fit KMeans (k=4 selected via Elbow Method and Silhouette Score)
kmeans_model = KMeans(n_clusters=4, n_init=10, random_state=42)
rfm['Cluster'] = kmeans_model.fit_predict(rfm_scaled)
```

**Cluster Evaluation:**

| k | Inertia | Silhouette Score |
|---|---:|---:|
| 2 | 6483.6 | 0.4328 |
| 3 | 4869.5 | 0.3365 |
| **4** | **3939.0** | **0.3375** |
| 5 | 3296.7 | 0.3162 |

**Selected k=4** — elbow flattens at k=4, matching the 4 business segments.

**Segment Labels (assigned via composite RFM rank):**

| Segment | Avg Recency (days) | Avg Frequency | Avg Monetary (£) | Customers |
|---|---:|---:|---:|---:|
| 🟢 High-Value | ~12 | ~14 | ~£8,088 | 713 |
| 🔵 Regular | ~72 | ~4 | ~£1,802 | 1,166 |
| 🟡 Occasional | ~18 | ~2 | ~£557 | 837 |
| 🔴 At-Risk | ~182 | ~1 | ~£341 | 1,622 |

---

### Step 6 — Product Recommendation System

```python
# Build CustomerID × Description purchase matrix
customer_idx    = {c: i for i, c in enumerate(df_clean['CustomerID'].unique())}
product_idx     = {p: i for i, p in enumerate(df_clean['Description'].unique())}
idx_to_product  = {i: p for p, i in product_idx.items()}

rows = df_clean['CustomerID'].map(customer_idx)
cols = df_clean['Description'].map(product_idx)
vals = df_clean['Quantity']

purchase_matrix = csr_matrix((vals, (rows, cols)),
                              shape=(len(customer_idx), len(product_idx)))

# Item-item cosine similarity
item_similarity = cosine_similarity(purchase_matrix.T, dense_output=False)
```

```python
def recommend_products(product_name, top_n=5):
    if product_name not in product_idx:
        return f"Product '{product_name}' not found."
    idx = product_idx[product_name]
    sims = item_similarity[idx].toarray().flatten()
    similar_idx = sims.argsort()[::-1]
    similar_idx = [i for i in similar_idx if i != idx][:top_n]
    return [(idx_to_product[i], round(sims[i], 3)) for i in similar_idx]
```

---

### Step 7 — Save Model Artifacts

```python
MODEL_DIR = r'C:\Users\sahat\OneDrive\Desktop\UCI Online Retail\models'
os.makedirs(MODEL_DIR, exist_ok=True)

with open(os.path.join(MODEL_DIR, 'scaler.pkl'),           'wb') as f: pickle.dump(scaler, f)
with open(os.path.join(MODEL_DIR, 'kmeans_model.pkl'),     'wb') as f: pickle.dump(kmeans_model, f)
with open(os.path.join(MODEL_DIR, 'cluster_label_map.pkl'),'wb') as f: pickle.dump(cluster_to_label, f)
with open(os.path.join(MODEL_DIR, 'item_similarity.pkl'),  'wb') as f: pickle.dump(item_similarity, f)
with open(os.path.join(MODEL_DIR, 'product_idx.pkl'),      'wb') as f: pickle.dump(product_idx, f)
with open(os.path.join(MODEL_DIR, 'idx_to_product.pkl'),   'wb') as f: pickle.dump(idx_to_product, f)
with open(os.path.join(MODEL_DIR, 'product_list.pkl'),     'wb') as f: pickle.dump(product_list, f)
```

---

## 📱 Streamlit App Features

### Tab 1 — 🎯 Product Recommendations
- Searchable dropdown of all 3,866 product names (`Description` column)
- Click **Get Recommendations**
- Displays 5 similar products with cosine similarity scores as styled cards

### Tab 2 — 👥 Customer Segmentation
- Enter **Recency** (days), **Frequency** (orders), **Monetary** (total £ spend)
- Click **Predict Cluster**
- Displays predicted segment with icon, description, and RFM summary table

---

## ▶️ How to Run the App

### 1. Install dependencies
```bash
pip install streamlit pandas numpy scikit-learn scipy
```

### 2. Make sure all 7 model pkl files are saved first
Run your notebook from top to bottom — Cell 91 and Cell 101 save all 7 pkl files to:
```
C:\Users\sahat\OneDrive\Desktop\UCI Online Retail\models\
```

### 3. Open Command Prompt and navigate to App folder
```bash
cd "C:\Users\sahat\OneDrive\Desktop\UCI Online Retail\App"
```

### 4. Run the app
```bash
streamlit run Streamlite.py
```

### 5. Open in browser
```
http://localhost:8501
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.8+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (KMeans, StandardScaler) |
| Similarity | Scikit-learn (cosine_similarity), SciPy (csr_matrix) |
| Statistical Analysis | SciPy (spearmanr) |
| Visualisation | Matplotlib, Seaborn |
| Web App | Streamlit |
| Notebook | Jupyter / VS Code |

---

## 📈 Key Business Insights

- **High-Value customers** (16% of base) buy frequently, recently, and spend the most — top priority for retention and loyalty programs
- **At-Risk customers** (37% of base) haven't bought in ~6 months — ideal for win-back campaigns
- **Peak purchase window: Mon–Thu, 10 AM–3 PM** — confirms B2B buyer base; Sunday promotions would be wasted spend
- **Frequency is the strongest predictor of Monetary value** (Spearman rho = +0.807, p < 0.001)
- **Basket size drives order value** — more unique products per order = higher revenue, validating the recommendation system as a key revenue lever

---

## 👩‍💻 Author

**Sutirtha Saha**
- 🔗 GitHub: [github.com/Sutirtha08-dotcom](https://github.com/Sutirtha08-dotcom)
- 🔗 LinkedIn: [linkedin.com/in/sutirthas](https://linkedin.com/in/sutirthas)

---

## 📄 License

This project is for educational and portfolio purposes.