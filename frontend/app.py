import os
import requests
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("API_URL", "https://diabeties-model-lin6a1frg-pranshu-8b9b.vercel.app/")

st.markdown("""
<style>
.stApp { background: #f5f7fb; }
.block-container { padding-top: 2rem; max-width: 1180px; }
.hero {
    padding: 28px 32px; border-radius: 20px;
    background: linear-gradient(120deg, #102a43, #176b87);
    color: white; margin-bottom: 22px;
}
.hero h1 { color: white; font-size: 2.1rem; margin-bottom: 6px; }
.hero p { color: #d9edf5; margin: 0; font-size: 1rem; }
.panel {
    background: white; border: 1px solid #e7ebf1; border-radius: 16px;
    padding: 20px 22px; margin-bottom: 16px;
}
.small-muted { color: #64748b; font-size: .9rem; }
div.stButton > button {
    background: #087e8b; color: white; border: 0; border-radius: 10px;
    padding: .65rem 1.3rem; font-weight: 600; width: 100%;
}
div.stButton > button:hover { background: #06616b; color: white; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🩺 Diabetes AI")
    st.caption("Prediction dashboard")
    st.divider()
    page = st.radio("Navigation", ["Prediction", "About", "API status"])
    st.divider()
    st.caption("Educational decision-support demo. Not for diagnosis.")

st.markdown("""
<div class="hero">
  <h1>Diabetes Risk Prediction</h1>
  <p>Enter the health measurements below to receive a machine-learning estimate.</p>
</div>
""", unsafe_allow_html=True)

def api_status():
    try:
        response = requests.get(f"{API_URL}/health", timeout=4)
        response.raise_for_status()
        return response.json(), None
    except Exception as exc:
        return None, str(exc)

if page == "Prediction":
    st.markdown("### Patient information")
    st.markdown('<p class="small-muted">Enter the eight values used by the model.</p>', unsafe_allow_html=True)

    with st.form("diabetes_form"):
        c1, c2 = st.columns(2)
        with c1:
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1,
                                           help="Number of times pregnant.")
            glucose = st.number_input("Glucose (mg/dL)", min_value=0.0, max_value=300.0, value=120.0, step=1.0)
            bp = st.number_input("Blood Pressure (mmHg)", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
            skin = st.number_input("Skin Thickness (mm)", min_value=0.0, max_value=100.0, value=20.0, step=1.0)
        with c2:
            insulin = st.number_input("Insulin (mu U/mL)", min_value=0.0, max_value=1000.0, value=79.0, step=1.0)
            bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0, step=0.1)
            dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
            age = st.number_input("Age (years)", min_value=1, max_value=120, value=30, step=1)

        submitted = st.form_submit_button("🔍 Predict", use_container_width=True)

    if submitted:
        payload = {
            "Pregnancies": int(pregnancies),
            "Glucose": float(glucose),
            "BloodPressure": float(bp),
            "SkinThickness": float(skin),
            "Insulin": float(insulin),
            "BMI": float(bmi),
            "DiabetesPedigreeFunction": float(dpf),
            "Age": int(age),
        }
        with st.spinner("Analysing the entered values..."):
            try:
                response = requests.post(f"{API_URL}/predict", json=payload, timeout=20)
                if response.status_code != 200:
                    st.error(f"API error: {response.json().get('detail', response.text)}")
                else:
                    result = response.json()
                    st.divider()
                    st.markdown("### Prediction result")
                    if result["prediction"] == 1:
                        st.error("The model indicates a higher likelihood of diabetes.")
                    else:
                        st.success("The model indicates a lower likelihood of diabetes.")

                    if result["probability_percent"] is not None:
                        probability = result["probability_percent"]
                        left, right = st.columns([1, 1])
                        with left:
                            st.metric("Estimated diabetes probability", f"{probability:.2f}%")
                            st.progress(min(max(probability / 100, 0.0), 1.0))
                        with right:
                            fig = go.Figure(go.Indicator(
                                mode="gauge+number",
                                value=probability,
                                number={"suffix": "%"},
                                title={"text": "Model probability"},
                                gauge={"axis": {"range": [0, 100]},
                                       "bar": {"color": "#087e8b"},
                                       "steps": [
                                           {"range": [0, 50], "color": "#d9f2e6"},
                                           {"range": [50, 100], "color": "#fde2e2"}
                                       ]}
                            ))
                            fig.update_layout(height=230, margin=dict(l=15, r=15, t=45, b=10))
                            st.plotly_chart(fig, use_container_width=True)
                    with st.expander("View submitted values"):
                        st.json(result["input_features"])
                    st.info(result["notice"])
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to FastAPI. Start the backend first using the instructions in README.md.")
            except Exception as exc:
                st.error(f"Something went wrong: {exc}")

elif page == "About":
    st.markdown("### About this application")
    st.write(
        "This project uses a supplied scikit-learn Logistic Regression model. "
        "The Streamlit interface collects eight input measurements and sends them "
        "to a FastAPI prediction endpoint."
    )
    st.markdown("**Input features**")
    st.write("Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age.")
    st.warning(
        "The included pickle expects 45 features. The backend currently assumes "
        "these were generated by degree-2 PolynomialFeatures from the eight raw inputs. "
        "Confirm this against the original training notebook and reproduce any scaler "
        "or other preprocessing before using predictions."
    )
    st.caption("This tool is for learning and demonstration, not clinical use.")

elif page == "API status":
    st.markdown("### Backend connection")
    data, error = api_status()
    if data:
        st.success("FastAPI is reachable and the model loaded.")
        st.json(data)
        st.markdown(f"API documentation: [{API_URL}/docs]({API_URL}/docs)")
    else:
        st.error("Backend is not available.")
        st.code(error or "Unknown error")
        st.caption("Start the backend with: uvicorn backend.main:app --reload")
