import streamlit as st
import joblib
from pgmpy.inference import VariableElimination

# Page Configuration
st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")

@st.cache_resource
def load_resources():
    # Ensure you have run train_model.py first to create this file
    try:
        model = joblib.load('models/bayesian_model.pkl')
        return VariableElimination(model)
    except FileNotFoundError:
        st.error("Model file not found. Please run 'python train_model.py' first.")
        return None

infer = load_resources()

st.title("🎓 Student Performance Predictor")
st.markdown("Enter the student's data below to predict performance probability.")

# Creating a clean form-like UI
with st.container():
    col1, col2 = st.columns(2)

    with col1:
        # User can now type hours from 0 to 24
        hours = st.number_input("Hours Studied", min_value=0, max_value=24, value=5)
        
        # Previous score levels
        prev_score = st.selectbox(
            "Previous Scores", 
            options=[0, 1, 2], 
            format_func=lambda x: ["Low (<60)", "Medium (60-80)", "High (>80)"][x]
        )

    with col2:
        # User can now type sleep hours from 0 to 12
        sleep = st.number_input("Sleep Hours", min_value=0, max_value=12, value=7)
        
        # Extracurricular dropdown
        extra_choice = st.selectbox("Participates in Extracurriculars", options=["No", "Yes"])
        extra = 1 if extra_choice == "Yes" else 0

st.divider()

# Predict Button
if st.button("Predict Performance", use_container_width=True):
    if infer:
        # Define evidence for the model
        # Note: If user input > 9 for hours, we clip it to 9 since the model 
        # was trained on that range to prevent inference errors.
        evidence = {
            'Hours Studied': min(hours, 9) if hours > 0 else 1, 
            'Prev_Score_Bin': prev_score,
            'Sleep Hours': min(sleep, 9) if sleep > 4 else 4,
            'Extracurricular Activities': extra
        }
        
        try:
            # Query the network
            result = infer.query(variables=['Perf_Bin'], evidence=evidence)
            probs = result.values
            
            # Display results
            st.subheader("Prediction Results")
            categories = ["Low", "Medium", "High"]
            cols = st.columns(3)
            
            for i, cat in enumerate(categories):
                with cols[i]:
                    st.metric(label=f"{cat} Probability", value=f"{probs[i]*100:.1f}%")
                    st.progress(float(probs[i]))
            
            # Final highlight
            best_cat = categories[probs.argmax()]
            st.success(f"The most likely outcome is **{best_cat} Performance**.")
            
        except Exception as e:
            st.error(f"Prediction Error: {e}")
    else:
        st.warning("Inference engine not loaded.")