import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide"
)

# ============================================================
# MODEL PATH — matches your notebook MODEL_DIR exactly
# ============================================================
MODEL_DIR = r'C:\Users\sahat\OneDrive\Desktop\UCI Online Retail\models'

# ============================================================
# LOAD ALL 7 PICKLE FILES
# ============================================================
@st.cache_resource
def load_artifacts():
    with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)

    with open(os.path.join(MODEL_DIR, 'kmeans_model.pkl'), 'rb') as f:
        kmeans_model = pickle.load(f)

    with open(os.path.join(MODEL_DIR, 'cluster_label_map.pkl'), 'rb') as f:
        cluster_label_map = pickle.load(f)

    with open(os.path.join(MODEL_DIR, 'item_similarity.pkl'), 'rb') as f:
        item_similarity = pickle.load(f)

    with open(os.path.join(MODEL_DIR, 'product_idx.pkl'), 'rb') as f:
        product_idx = pickle.load(f)

    with open(os.path.join(MODEL_DIR, 'idx_to_product.pkl'), 'rb') as f:
        idx_to_product = pickle.load(f)

    with open(os.path.join(MODEL_DIR, 'product_list.pkl'), 'rb') as f:
        product_list = pickle.load(f)

    return (scaler, kmeans_model, cluster_label_map,
            item_similarity, product_idx, idx_to_product, product_list)


scaler, kmeans_model, cluster_label_map, \
    item_similarity, product_idx, idx_to_product, product_list = load_artifacts()

# ============================================================
# SEGMENT INFO
# ============================================================
SEGMENT_ICONS = {
    'High-Value' : '🟢',
    'Regular'    : '🔵',
    'Occasional' : '🟡',
    'At-Risk'    : '🔴',
}

SEGMENT_DESC = {
    'High-Value' : 'Recent, frequent and big-spending customers. Prioritise loyalty rewards and retention.',
    'Regular'    : 'Steady purchasers but not top spenders. Good candidates for upsell campaigns.',
    'Occasional' : 'Infrequent buyers with light spend. Use frequency-building campaigns to convert them.',
    'At-Risk'    : 'Have not purchased in a long time. Target with win-back offers and re-engagement emails.',
}

SEGMENT_COLOR = {
    'High-Value' : '#1a7a4a',
    'Regular'    : '#1a4a8a',
    'Occasional' : '#8a6a1a',
    'At-Risk'    : '#8a1a1a',
}

# ============================================================
# FUNCTIONS
# ============================================================
def recommend_products(product_name, top_n=5):
    """
    Item-based collaborative filtering.
    Matches recommend_products() from your notebook Cell 95.
    """
    if product_name not in product_idx:
        return None
    idx  = product_idx[product_name]
    sims = item_similarity[idx].toarray().flatten()
    sim_idx = sims.argsort()[::-1]
    sim_idx = [i for i in sim_idx if i != idx][:top_n]
    return [(idx_to_product[i], round(float(sims[i]), 3)) for i in sim_idx]


def predict_segment(recency, frequency, monetary):
    """
    Matches your notebook pipeline:
    log1p → StandardScaler → KMeans → cluster_to_label
    """
    log_df = pd.DataFrame(
        [[np.log1p(recency), np.log1p(frequency), np.log1p(monetary)]],
        columns=['Recency', 'Frequency', 'Monetary']
    )
    scaled  = scaler.transform(log_df)
    cluster = int(kmeans_model.predict(scaled)[0])
    return cluster_label_map[cluster]


# ============================================================
# CUSTOM CSS — forces card text to always be visible
# ============================================================
st.markdown("""
<style>
.product-card {
    background-color : #ffffff;
    border           : 1px solid #d0d0d0;
    border-radius    : 12px;
    padding          : 16px;
    height           : 180px;
    display          : flex;
    flex-direction   : column;
    justify-content  : space-between;
}
.product-name {
    font-size   : 13px;
    font-weight : 700;
    color       : #111111 !important;
    line-height : 1.4;
}
.product-score {
    font-size : 12px;
    color     : #444444 !important;
}
.segment-box {
    background-color : #f0f4ff;
    border-left      : 6px solid #3a6fd8;
    border-radius    : 8px;
    padding          : 20px 24px;
    margin-top       : 12px;
}
.segment-title {
    font-size   : 26px;
    font-weight : 800;
    color       : #111111 !important;
}
.segment-desc {
    font-size   : 15px;
    color       : #333333 !important;
    margin-top  : 6px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# HEADER
# ============================================================
st.title('🛒 Shopper Spectrum')
st.caption('Customer Segmentation & Product Recommendations — UCI Online Retail Dataset')
st.divider()

# ============================================================
# TABS
# ============================================================
tab1, tab2 = st.tabs(['🎯 Product Recommendations', '👥 Customer Segmentation'])


# ----------------------------------------------------------
# TAB 1 — PRODUCT RECOMMENDATIONS
# ----------------------------------------------------------
with tab1:

    st.subheader('🎯 Find Similar Products')
    st.write('Select a product from the dropdown to get 5 similar products '
             'based on item-based collaborative filtering.')

    st.markdown('---')

    selected_product = st.selectbox(
        label       = 'Product Name',
        options     = product_list,
        index       = None,
        placeholder = 'Start typing a product name...',
    )

    clicked_rec = st.button('Get Recommendations', type='primary', key='btn_rec')

    if clicked_rec:
        if not selected_product:
            st.warning('⚠️ Please select a product from the dropdown first.')
        else:
            results = recommend_products(selected_product, top_n=5)

            if results is None:
                st.error(f"❌ Product '{selected_product}' not found in the catalog.")
            else:
                st.success(f'✅ Top 5 products similar to  **{selected_product}**')
                st.markdown('<br>', unsafe_allow_html=True)

                cols = st.columns(5)
                for col, (prod_name, score) in zip(cols, results):
                    with col:
                        st.markdown(f"""
                        <div class="product-card">
                            <p class="product-name">{prod_name.title()}</p>
                            <p class="product-score">🔗 Similarity: {score:.3f}</p>
                        </div>
                        """, unsafe_allow_html=True)


# ----------------------------------------------------------
# TAB 2 — CUSTOMER SEGMENTATION
# ----------------------------------------------------------
with tab2:

    st.subheader('👥 Predict Customer Segment')
    st.write('Enter the customer\'s RFM values below and click '
             '**Predict Cluster** to find their segment.')

    st.markdown('---')

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('**Recency**')
        recency = st.number_input(
            label    = 'Days since last purchase',
            min_value = 0,
            max_value = 1000,
            value    = 30,
            step     = 1,
            key      = 'recency'
        )

    with col2:
        st.markdown('**Frequency**')
        frequency = st.number_input(
            label    = 'Number of purchases',
            min_value = 1,
            max_value = 500,
            value    = 5,
            step     = 1,
            key      = 'frequency'
        )

    with col3:
        st.markdown('**Monetary**')
        monetary = st.number_input(
            label    = 'Total spend (£)',
            min_value = 0.0,
            max_value = 300000.0,
            value    = 500.0,
            step     = 10.0,
            key      = 'monetary'
        )

    st.markdown('<br>', unsafe_allow_html=True)
    clicked_seg = st.button('Predict Cluster', type='primary', key='btn_seg')

    if clicked_seg:
        segment = predict_segment(recency, frequency, monetary)
        icon    = SEGMENT_ICONS.get(segment, '⚪')
        desc    = SEGMENT_DESC.get(segment, '')
        color   = SEGMENT_COLOR.get(segment, '#333333')

        st.markdown('<br>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="segment-box" style="border-left-color:{color};">
            <p class="segment-title">{icon} {segment}</p>
            <p class="segment-desc">{desc}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<br>', unsafe_allow_html=True)

        # RFM input summary table
        st.markdown('#### 📋 RFM Values Entered')
        rfm_table = pd.DataFrame({
            'RFM Metric' : ['Recency (days)', 'Frequency (orders)', 'Monetary (£)'],
            'Value'      : [recency, frequency, f'£{monetary:,.2f}'],
            'Interpretation' : [
                'Lower is better — bought more recently',
                'Higher is better — bought more often',
                'Higher is better — spent more overall'
            ]
        })
        st.table(rfm_table)

        # Quick guide
        st.markdown('#### 🗺️ All Segment Reference')
        ref = pd.DataFrame({
            'Segment'    : ['🟢 High-Value', '🔵 Regular', '🟡 Occasional', '🔴 At-Risk'],
            'Recency'    : ['Very Low (~12 days)', 'Moderate (~72 days)', 'Low (~18 days)', 'Very High (~182 days)'],
            'Frequency'  : ['Very High (~14)', 'Moderate (~4)', 'Very Low (~2)', 'Very Low (~1)'],
            'Monetary'   : ['~£8,088', '~£1,802', '~£557', '~£341'],
            'Action'     : ['Loyalty rewards', 'Upsell campaigns', 'Frequency campaigns', 'Win-back offers']
        })
        st.dataframe(ref, use_container_width=True, hide_index=True)


# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption(
    'Shopper Spectrum | KMeans Clustering (RFM) + '
    'Item-Based Collaborative Filtering (Cosine Similarity) | '
    'UCI Online Retail Dataset 2022–2023'
)