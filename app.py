import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import pickle
import pandas as pd
st.set_page_config(page_title="Salary Prediction System", layout="wide")
st.markdown(
    """
    <style>
    body { background-color: #444444; color: #ffffff; }
    .stApp { background-color: #444444; }
    .css-1d391kg { background-color: #555555; }
    .css-1cpxqw2, .css-10trblm, .css-1v3fvcr, .css-1q8dd3e { color: #ffffff !important; }
    h1, h2, h3, h4, h5, h6 { color: #ffffff !important; }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <style>
    body { background-color: #000000; color: #ffffff; }
    .stApp { background-color: #000000; }
    .css-1d391kg { background-color: #111111; }
    h1, h2, h3, h4, h5, h6 { color: #ffffff !important; }
    label { color: #000000 !important; }
    .st-cw { color: #000000 !important; }
    .st-cx { color: #000000 !important; }
    .st-cy { color: #000000 !important; }
    .st-cz { color: #000000 !important; }
    </style>
    """,
    unsafe_allow_html=True
)
st.title("💼 Salary Prediction System")
st.write("<span style='color:#f5f5f5'>Select details to predict salary and view dashboard analytics.</span>", unsafe_allow_html=True)

# Load model with error handling
try:
    model = pickle.load(open("model.pkl", "rb"))
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Sidebar for input
st.sidebar.markdown(
    """
    <style>
    /* make sure sidebar headers stay black even if global h1-h6 are white */
    section[data-testid="stSidebar"] h2 {
        color: #000000 !important;
    }
    </style>
    <h2 style='color:#000000 !important;background:transparent !important;padding:8px !important;border-radius:6px !important;'>Input Features</h2>
    """,
    unsafe_allow_html=True
)
experience_options = [1, 2, 3, 5, 7, 10, 12, 15, 18, 20]
experience = st.sidebar.selectbox("Years of Experience", experience_options)
education = st.sidebar.selectbox("Education Level", ["Graduate", "Postgraduate", "PhD"])
age_options = [22, 25, 28, 32, 35, 40, 45, 50, 55, 60]
age = st.sidebar.selectbox("Age", age_options)

# Encode education
edu_map = {"Graduate": 1, "Postgraduate": 2, "PhD": 3}
education_encoded = edu_map[education]

# Prediction
# initialize history list in session state if not present
if "history" not in st.session_state:
    st.session_state.history = []

if st.sidebar.button("Predict Salary"):
    input_data = np.array([[experience, education_encoded, age]])
    try:
        prediction = model.predict(input_data)
        salary_estimate = int(prediction[0])
        st.sidebar.success(f"Estimated Salary: ₹{salary_estimate}")
        # record history
        st.session_state.history.append({
            "experience": experience,
            "education": education,
            "age": age,
            "predicted_salary": salary_estimate,
        })
    except Exception as e:
        st.sidebar.error(f"Prediction error: {e}")

# show history in sidebar (below the button)
if st.session_state.history:
    # add CSS override to ensure header text is black
    st.sidebar.markdown(
        """
        <style>
        section[data-testid="stSidebar"] h3 {
            color: #000000 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("### 🔁 <span style='color:#000000'>Prediction History</span>", unsafe_allow_html=True)
    for entry in reversed(st.session_state.history):
        st.sidebar.write(
            f"{entry['experience']} yrs, {entry['education']}, age {entry['age']} → ₹{entry['predicted_salary']}"
        )

# Dashboard main area
st.header("Salary Analytics")
try:
    df = pd.read_csv("dataset.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df["experience"], df["salary"], marker="o", label="Salary vs Experience")
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary (₹)")
    ax.set_title("Salary Trend by Experience")
    ax.legend()
    st.pyplot(fig)
except Exception as e:
    st.error(f"Dashboard error: {e}")