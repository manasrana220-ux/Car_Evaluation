import streamlit as st
import pandas as pd
import joblib

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Car Evaluation Predictor",
    page_icon="🚗",
    layout="centered"
)

# =========================
# CUSTOM CSS
# =========================
st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #00BFFF;
}

.subtitle {
    text-align: center;
    color: #CFCFCF;
    font-size: 18px;
    margin-bottom: 30px;
}

.stButton>button {
    width: 100%;
    background: linear-gradient(90deg,#00BFFF,#1E90FF);
    color: white;
    border-radius: 12px;
    height: 3.2em;
    font-size: 20px;
    font-weight: bold;
    border: none;
}

.stButton>button:hover {
    background: linear-gradient(90deg,#1E90FF,#00BFFF);
    color: white;
}

.result-box {
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
    margin-top: 25px;
}

.acc {
    background-color: #1f4e79;
    color: white;
}

.good {
    background-color: #2e8b57;
    color: white;
}

.unacc {
    background-color: #8b0000;
    color: white;
}

.vgood {
    background-color: #ff8c00;
    color: white;
}

.info-card {
    background-color: #262730;
    padding: 15px;
    border-radius: 12px;
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================
model = joblib.load("car_evaluation_svm_model.pkl")

# =========================
# TITLE
# =========================
st.markdown('<p class="title">🚗 Car Evaluation Prediction</p>', unsafe_allow_html=True)

st.markdown(
    '<p class="subtitle">Interactive AI-powered car quality prediction system</p>',
    unsafe_allow_html=True
)

# =========================
# MAPPINGS
# =========================
buying_mapping = {'vhigh': 3, 'high': 0, 'med': 2, 'low': 1}
maint_mapping = {'vhigh': 3, 'high': 0, 'med': 2, 'low': 1}
doors_mapping = {'2': 0, '3': 1, '4': 2, '5more': 3}
persons_mapping = {'2': 0, '4': 1, 'more': 2}
lug_boot_mapping = {'big': 0, 'med': 1, 'small': 2}
safety_mapping = {'high': 0, 'low': 1, 'med': 2}

# =========================
# OUTPUT LABELS
# =========================
target_inverse_mapping = {
    0: 'acc',
    1: 'good',
    2: 'unacc',
    3: 'vgood'
}

# =========================
# USER INPUT SECTION
# =========================
col1, col2 = st.columns(2)

with col1:
    buying = st.selectbox(
        "💰 Buying Price",
        list(buying_mapping.keys())
    )

    doors = st.selectbox(
        "🚪 Number of Doors",
        list(doors_mapping.keys())
    )

    lug_boot = st.selectbox(
        "🧳 Luggage Boot Size",
        list(lug_boot_mapping.keys())
    )

with col2:
    maint = st.selectbox(
        "🔧 Maintenance Cost",
        list(maint_mapping.keys())
    )

    persons = st.selectbox(
        "👨‍👩‍👧 Persons Capacity",
        list(persons_mapping.keys())
    )

    safety = st.selectbox(
        "🛡 Safety Level",
        list(safety_mapping.keys())
    )

# =========================
# PREDICTION BUTTON
# =========================
if st.button("🚀 Predict Car Evaluation"):

    # Encode Input
    encoded_input = pd.DataFrame([[
        buying_mapping[buying],
        maint_mapping[maint],
        doors_mapping[doors],
        persons_mapping[persons],
        lug_boot_mapping[lug_boot],
        safety_mapping[safety]
    ]],
    columns=[
        'buying',
        'maint',
        'doors',
        'persons',
        'lug_boot',
        'safety'
    ])

    # Prediction
    prediction = model.predict(encoded_input)

    # Convert Output
    result = target_inverse_mapping[prediction[0]]

    # =========================
    # FULL OUTPUT EXPLANATION
    # =========================
    if result == "acc":
        st.markdown(
            """
            <div class="result-box acc">
            ✅ ACCEPTABLE CAR
            </div>
            """,
            unsafe_allow_html=True
        )

        st.info("This car is acceptable for normal usage.")

    elif result == "good":
        st.markdown(
            """
            <div class="result-box good">
            ⭐ GOOD CAR
            </div>
            """,
            unsafe_allow_html=True
        )

        st.success("This car has good overall quality and performance.")

    elif result == "unacc":
        st.markdown(
            """
            <div class="result-box unacc">
            ❌ UNACCEPTABLE CAR
            </div>
            """,
            unsafe_allow_html=True
        )

        st.error("This car is not recommended based on the selected features.")

    elif result == "vgood":
        st.markdown(
            """
            <div class="result-box vgood">
            🏆 VERY GOOD CAR
            </div>
            """,
            unsafe_allow_html=True
        )

        st.success("Excellent car with very high evaluation.")

    # =========================
    # SHOW INPUT SUMMARY
    # =========================
    st.markdown("### 📋 Selected Features")

    summary_df = pd.DataFrame({
        "Feature": [
            "Buying Price",
            "Maintenance",
            "Doors",
            "Persons Capacity",
            "Luggage Boot",
            "Safety"
        ],
        "Value": [
            buying,
            maint,
            doors,
            persons,
            lug_boot,
            safety
        ]
    })

    st.table(summary_df)

# =========================
# FOOTER
# =========================
st.markdown("---")
st.markdown(
    "<center>Made with ❤️ using Streamlit</center>",
    unsafe_allow_html=True
)