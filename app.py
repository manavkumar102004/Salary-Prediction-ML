import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SalaryAI | Prediction Dashboard",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# SESSION STATE
# ==========================================

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("salary_prediction_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# ==========================================
# THEME COLORS
# ==========================================

dark_mode = st.session_state.theme == "Dark"

if dark_mode:

    bg = "#0B1020"
    card = "#151D32"
    text = "#F1F5F9"
    muted = "#94A3B8"
    accent = "#8B5CF6"
    border = "#27334D"

else:

    bg = "#F4F7FC"
    card = "#FFFFFF"
    text = "#172033"
    muted = "#64748B"
    accent = "#6D5DFB"
    border = "#E2E8F0"

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown(f"""
<style>

.stApp {{
    background: {bg};
    color: {text};
}}

[data-testid="stSidebar"] {{
    background: {card};
    border-right: 1px solid {border};
}}

[data-testid="stHeader"] {{
    background: transparent;
}}

.block-container {{
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}}

h1, h2, h3, p, label {{
    color: {text};
}}

.hero {{
    background: linear-gradient(
        120deg,
        #4F46E5,
        #7C3AED,
        #2563EB
    );

    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 12px 35px rgba(79,70,229,0.2);
}}

.hero h1 {{
    color: white !important;
    font-size: 38px;
    font-weight: 800;
}}

.hero p {{
    color: #E0E7FF !important;
    font-size: 16px;
}}

.metric-card {{
    background: {card};
    border: 1px solid {border};
    padding: 22px;
    border-radius: 16px;
    min-height: 125px;
    transition: 0.3s;
}}

.metric-card:hover {{
    transform: translateY(-4px);
    border-color: {accent};
}}

.metric-title {{
    color: {muted};
    font-size: 14px;
    margin-bottom: 12px;
}}

.metric-value {{
    color: {text};
    font-size: 27px;
    font-weight: 800;
}}

.section-card {{
    background: {card};
    border: 1px solid {border};
    padding: 25px;
    border-radius: 18px;
    margin-bottom: 20px;
}}

div.stButton > button {{
    background: linear-gradient(
        100deg,
        #6366F1,
        #8B5CF6
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    font-weight: 700;
    width: 100%;
    transition: 0.3s;
}}

div.stButton > button:hover {{
    transform: translateY(-2px);
    color: white;
    border: none;
}}

footer {{
    visibility: hidden;
}}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 💰 SalaryAI")

    st.caption("MACHINE LEARNING PLATFORM")

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Select Page",
        [
            "🏠 Dashboard",
            "💰 Salary Predictor",
            "📊 Analytics",
            "🧠 Model Insights"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Appearance")

    selected_theme = st.toggle(
        "Light Mode",
        value=not dark_mode
    )

    new_theme = "Light" if selected_theme else "Dark"

    if new_theme != st.session_state.theme:
        st.session_state.theme = new_theme
        st.rerun()

    st.divider()

    st.caption("Powered by Python & Scikit-learn")

    st.caption("SalaryAI v2.0")

# ==========================================
# MODEL INFORMATION
# ==========================================

coefficient = float(model.coef_[0])
intercept = float(model.intercept_)

# ==========================================
# DASHBOARD
# ==========================================

if page == "🏠 Dashboard":

    st.markdown("""
    <div class="hero">

        <h1>Welcome to SalaryAI 🚀</h1>

        <p>
        Intelligent Salary Prediction Dashboard
        powered by Machine Learning.
        </p>

        <p>
        Predict salaries, explore analytics and
        understand your Machine Learning model.
        </p>

    </div>
    """, unsafe_allow_html=True)

    # METRICS

    total_predictions = len(st.session_state.history)

    latest = st.session_state.last_prediction

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.markdown(f"""
        <div class="metric-card">

        <div class="metric-title">ML Algorithm</div>

        <div class="metric-value">Linear Regression</div>

        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown(f"""
        <div class="metric-card">

        <div class="metric-title">Total Predictions</div>

        <div class="metric-value">{total_predictions}</div>

        </div>
        """, unsafe_allow_html=True)

    with c3:

        value = (
            f"{latest['salary']:,.2f}"
            if latest else "Not Available"
        )

        st.markdown(f"""
        <div class="metric-card">

        <div class="metric-title">Latest Prediction</div>

        <div class="metric-value">{value}</div>

        </div>
        """, unsafe_allow_html=True)

    with c4:

        st.markdown(f"""
        <div class="metric-card">

        <div class="metric-title">Model Type</div>

        <div class="metric-value">Regression</div>

        </div>
        """, unsafe_allow_html=True)

    st.write("")

    left, right = st.columns([1.4, 1])

    with left:

        st.markdown("### 📈 Prediction Trend")

        if st.session_state.history:

            history_df = pd.DataFrame(
                st.session_state.history
            )

            st.line_chart(
                history_df.set_index("Experience")["Salary"]
            )

        else:

            st.info(
                "Your prediction history will appear here "
                "after making predictions."
            )

    with right:

        st.markdown("### ⚙️ Model Configuration")

        st.markdown(f"""
        <div class="section-card">

        <p><b>Algorithm:</b> Linear Regression</p>

        <p><b>Learning Type:</b> Supervised Learning</p>

        <p><b>ML Category:</b> Regression</p>

        <p><b>Input Feature:</b> Years of Experience</p>

        <p><b>Target:</b> Salary</p>

        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🚀 Quick Start")

    if st.button("Start Salary Prediction"):

        st.session_state.history
        st.session_state.last_prediction

        st.info("Select Salary Predictor from the sidebar.")

# ==========================================
# SALARY PREDICTOR
# ==========================================

elif page == "💰 Salary Predictor":

    st.markdown("""
    <div class="hero">

    <h1>Salary Prediction 💰</h1>

    <p>
    Enter your professional experience
    and let AI estimate your salary.
    </p>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Enter Your Information")

    col1, col2 = st.columns([1, 1])

    with col1:

        experience = st.number_input(
            "Years of Experience",
            min_value=0.0,
            max_value=50.0,
            value=2.0,
            step=0.5
        )

        st.caption(
            "Enter your total professional work experience."
        )

    with col2:

        st.markdown(
            "#### Your Input Summary"
        )

        st.markdown(
            f"### {experience} Years"
        )

        st.caption("Experience selected")

    if st.button(
        "✨ Predict My Salary",
        use_container_width=True
    ):

        input_data = pd.DataFrame({
            "YearsExperience": [experience]
        })

        prediction = float(
            model.predict(input_data)[0]
        )

        st.session_state.last_prediction = {
            "experience": experience,
            "salary": prediction
        }

        st.session_state.history.append({
            "Experience": experience,
            "Salary": prediction
        })

        st.success("Prediction Successfully Generated!")

    if st.session_state.last_prediction:

        result = st.session_state.last_prediction

        st.write("")

        st.markdown("### 🎯 Prediction Result")

        st.markdown(f"""
        <div class="hero">

        <p>Estimated Salary</p>

        <h1>{result['salary']:,.2f}</h1>

        <p>
        Based on {result['experience']} years
        of professional experience.
        </p>

        </div>
        """, unsafe_allow_html=True)

        st.info(
            "This is a model estimate, not a guaranteed salary. "
            "Predictions outside the training data range may be unreliable."
        )

# ==========================================
# ANALYTICS
# ==========================================

elif page == "📊 Analytics":

    st.markdown("""
    <div class="hero">

    <h1>Analytics Dashboard 📊</h1>

    <p>
    Explore your salary prediction history
    and machine learning results.
    </p>

    </div>
    """, unsafe_allow_html=True)

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total Predictions",
                len(history_df)
            )

        with col2:

            st.metric(
                "Average Predicted Salary",
                f"{history_df['Salary'].mean():,.2f}"
            )

        st.markdown("### Salary vs Experience")

        st.scatter_chart(
            history_df,
            x="Experience",
            y="Salary"
        )

        st.markdown("### Prediction Records")

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv = history_df.to_csv(index=False)

        st.download_button(
            "📥 Download Prediction History",
            data=csv,
            file_name="salary_predictions.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.history = []

            st.session_state.last_prediction = None

            st.rerun()

    else:

        st.info(
            "No prediction records available. "
            "Make your first prediction to see analytics."
        )

# ==========================================
# MODEL INSIGHTS
# ==========================================

elif page == "🧠 Model Insights":

    st.markdown("""
    <div class="hero">

    <h1>Machine Learning Insights 🧠</h1>

    <p>
    Understand how the Linear Regression
    model generates salary predictions.
    </p>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Model Information")

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "Coefficient",
            round(coefficient, 2)
        )

    with c2:

        st.metric(
            "Intercept",
            round(intercept, 2)
        )

    st.markdown("### Linear Regression Equation")

    st.latex(
        r"Salary = b_0 + b_1 \times Experience"
    )

    st.code(
        f"Salary = {intercept:.2f} + "
        f"({coefficient:.2f} * Experience)"
    )

    st.markdown("### How Does It Work?")

    st.write("""
    1. User enters years of experience.

    2. Input data is passed to the trained ML model.

    3. Linear Regression calculates the predicted salary.

    4. The predicted result is displayed on the dashboard.
    """)

    st.markdown("### Model Architecture")

    st.markdown("""
    **Input:** Years of Experience

    ↓

    **Machine Learning Algorithm:** Linear Regression

    ↓

    **Output:** Predicted Salary
    """)

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    f"<center style='color:{muted};'>"
    "SalaryAI | Machine Learning Salary Prediction System"
    "<br>Built with Python, Scikit-learn and Streamlit"
    "</center>",
    unsafe_allow_html=True
)
