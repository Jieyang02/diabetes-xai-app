import streamlit as st
import pandas as pd
import joblib
import numpy as np
import shap
import dice_ml
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Diabetes AI Diagnostics", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    html, body, [class*="css"] { font-family: 'Helvetica Neue', sans-serif; }
    [data-testid="stSidebar"] label { font-size: 16px !important; font-weight: bold; }
    div.stButton > button:first-child {
        background-color: #0099ff; color: white; font-size: 18px; height: 3em; border-radius: 10px;
    }
    [data-testid="stMetricValue"] { font-size: 32px !important; }
    .stAlert { padding-top: 1rem; padding-bottom: 1rem; }
    </style>
    """, unsafe_allow_html=True)

# --- 1. LOAD ASSETS & SESSION STATE ---
if 'analyzed' not in st.session_state:
    st.session_state.analyzed = False
if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None

@st.cache_resource
def load_assets():
    try:
        model = joblib.load('diabetes_model.pkl')
        # We need a background dataset for SHAP/DiCE. 
        # Ideally this is a summary (kmeans) or a small sample of training data
        data = pd.read_csv('train_sample.csv') 
        return model, data
    except FileNotFoundError:
        st.error("🚨 System Error: Model files ('diabetes_model.pkl' or 'X_train_sample.csv') not found.")
        st.stop()

model, train_data = load_assets()

# --- 2. WRAPPERS ---
class ModelWrapper:
    def __init__(self, model):
        self.model = model
    def predict(self, X):
        return self.model.predict(X.astype(float))
    def predict_proba(self, X):
        return self.model.predict_proba(X.astype(float))

custom_model = ModelWrapper(model)

# --- 3. SIDEBAR ---
st.sidebar.title("🩺 Patient Intake")
st.sidebar.markdown("Enter patient vitals below.")

gender_map = {'Female': 0, 'Male': 1}
smoking_map = {'never': 0, 'No Info': 1, 'former': 2, 'not current': 2, 'ever': 3, 'current': 4}

with st.sidebar.form("patient_data"):
    with st.expander("👤 Demographics", expanded=True):
        c1, c2 = st.columns(2)
        gender_key = c1.selectbox("Gender", list(gender_map.keys()))
        age = c2.number_input("Age", 0.0, 100.0, 45.0, step=1.0, format="%.0f")
        smoking_key = st.selectbox("Smoking History", list(smoking_map.keys()))

    with st.expander("❤️ Medical History", expanded=True):
        c1, c2 = st.columns(2)
        hypertension = c1.checkbox("Hypertension")
        heart_disease = c2.checkbox("Heart Disease")

    with st.expander("🧪 Lab Results", expanded=True):
        bmi = st.slider("BMI", 10.0, 60.0, 27.0, step=0.1, format="%.1f")
        c1, c2 = st.columns(2)
        hba1c = c1.number_input("HbA1c", 3.0, 9.0, 5.5, step=0.1, format="%.1f")
        glucose = c2.number_input("Glucose", 50.0, 300.0, 140.0, step=5.0, format="%.1f")
    
    st.markdown("<br>", unsafe_allow_html=True)
    submit = st.form_submit_button("🔍 Run Diagnostics")

if submit:
    st.session_state.analyzed = True

# --- 4. MAIN ANALYSIS ---
st.title("Diabetes AI Diagnostic Support")
st.markdown("---")

if st.session_state.analyzed:
    # A. Preprocess Input
    input_dict = {
        'gender': float(gender_map[gender_key]),
        'age': float(age),
        'hypertension': 1.0 if hypertension else 0.0,
        'heart_disease': 1.0 if heart_disease else 0.0,
        'smoking_history': float(smoking_map[smoking_key]),
        'bmi': float(bmi),
        'HbA1c_level': float(hba1c),
        'blood_glucose_level': float(glucose)
    }
    input_df = pd.DataFrame([input_dict])

    # B. Maps
    rev_gender = {v: k for k, v in gender_map.items()}
    rev_smoking = {v: k for k, v in smoking_map.items()}

    # C. Prediction
    prediction = custom_model.predict(input_df)[0]
    prob = custom_model.predict_proba(input_df)[0][1]

    # D. Top Level UI
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        st.metric("Risk Status", "High Risk" if prediction == 1 else "Low Risk", 
                 "Diabetic" if prediction == 1 else "Healthy",
                 delta_color="inverse" if prediction == 1 else "normal")
    with c2:
        st.metric("Model Confidence", f"{prob:.1%}")
    with c3:
        if prediction == 1:
            st.error("⚠️ **AI Alert:** Clinical patterns match diabetes profile. Review XAI analysis below.")
        else:
            st.success("✅ **AI Assessment:** Patient vitals are within healthy parameters.")

    st.markdown("---")

    # --- 5. STAKEHOLDER TABS ---
    st.subheader("🔎 Stakeholder Analysis")
    tab_doc, tab_patient, tab_admin = st.tabs([
        "🩺 Clinical Specialist (Validation)", 
        "👤 Patient (Action Plan)", 
        "⚖️ Regulator (Fairness Audit)"
    ])

    # --- SHARED SHAP CALCULATION ---
    if hasattr(model, 'named_steps'):
        lgbm_step = model.named_steps['classifier']
    else:
        lgbm_step = model 
    
    explainer = shap.TreeExplainer(lgbm_step)
    shap_values = explainer(input_df)
    
    # Handle dimensions (Binary vs Multiclass output shapes)
    if isinstance(shap_values, list) or (len(shap_values.shape) == 3):
        shap_values_to_plot = shap_values[:, :, 1]
    else:
        shap_values_to_plot = shap_values
    
    single_explanation = shap_values_to_plot[0]

    # --- TAB 1: CLINICAL ---
    with tab_doc:
        st.markdown("### 👨‍⚕️ Logic Validation")
        st.write("Does the model's reasoning align with medical guidelines?")
        
        # 1. Feature Dominance Analysis
        vals = np.abs(single_explanation.values)
        total_importance = np.sum(vals)
        top_idx = np.argmax(vals)
        top_feat = input_df.columns[top_idx]
        top_pct = (vals[top_idx] / total_importance) * 100

        # Contextual Logic Library
        if top_feat in ['HbA1c_level', 'blood_glucose_level']:
            status = "✅ Medically Sound"
            desc = f"The model relies {top_pct:.1f}% on <b>{top_feat}</b>, which is the gold standard for diagnosis."
            bg = "#e8f5e9" # Green tint
        elif top_feat == 'bmi':
            status = "⚠️ Obesity Driven"
            desc = f"The primary driver is <b>BMI</b> ({top_pct:.1f}%). Verify if this aligns with patient phenotype."
            bg = "#fff3e0" # Orange tint
        else:
            status = "🛑 Unusual Pattern"
            desc = f"Unexpectedly, the model is prioritizing <b>{top_feat}</b> ({top_pct:.1f}% impact). Clinical review recommended."
            bg = "#ffebee" # Red tint

        st.markdown(f"""
        <div style="background-color: {bg}; padding: 15px; border-radius: 8px; border-left: 5px solid #666;">
            <strong>{status}:</strong> {desc}
        </div>
        """, unsafe_allow_html=True)
        
        # 2. Waterfall Plot
        st.markdown("#### Feature Contribution Waterfall")
        # Update display names for plot
        display_names = []
        for col in input_df.columns:
            val = input_df[col].iloc[0]
            if col == 'gender': display_names.append(rev_gender.get(int(val)))
            elif col == 'smoking_history': display_names.append(rev_smoking.get(int(val)))
            elif col in ['hypertension', 'heart_disease']: display_names.append("Yes" if val==1 else "No")
            elif col in ['bmi', 'HbA1c_level', 'blood_glucose_level']: display_names.append(f"{val:.1f}")
            else: display_names.append(f"{int(val)}")
        
        single_explanation.data = np.array(display_names)
        
        fig, ax = plt.subplots(figsize=(9, 4))
        shap.plots.waterfall(single_explanation, show=False, max_display=7)
        st.pyplot(fig)
        plt.close(fig)

    with tab_patient:
        st.markdown("### 📝 Personalized Action Plan")
        
        if prediction == 0:
            st.info("You are currently **Healthy**. No changes required.")
        else:
            st.write("Analysing potential pathways to reach 'Low Risk' status...")
            
            with st.spinner("Generating diverse lifestyle scenarios..."):
                try:
                    # --- 1. SETUP DiCE ---
                    dice_data = train_data.copy().astype(float)
                    input_row = input_df.copy()
                    input_row['diabetes'] = prediction
                    
                    if 'diabetes' not in dice_data.columns:
                        dice_data['diabetes'] = custom_model.predict(dice_data)

                    d_data = pd.concat([dice_data.sample(500), input_row], ignore_index=True)

                    d = dice_ml.Data(
                        dataframe=d_data, 
                        continuous_features=['age', 'bmi', 'HbA1c_level', 'blood_glucose_level'], 
                        outcome_name='diabetes'
                    )
                    m = dice_ml.Model(model=custom_model, backend="sklearn")
                    exp = dice_ml.Dice(d, m, method="random")
                    
                    # --- 2. GENERATE 3 OPTIONS ---
                    dice_exp = exp.generate_counterfactuals(
                        input_df, 
                        total_CFs=3, 
                        desired_class=0,
                        features_to_vary=['bmi', 'HbA1c_level', 'blood_glucose_level']
                    )
                    
                    cf_df = dice_exp.cf_examples_list[0].final_cfs_df.copy()
                    
                    # --- 3. FORMATTING ---
                    # Columns = Health Metrics
                    # Rows = Scenarios
                    
                    target_cols = ['HbA1c_level', 'blood_glucose_level', 'bmi']
                    friendly_names = {'HbA1c_level': 'HbA1c', 'blood_glucose_level': 'Glucose', 'bmi': 'BMI'}
                    
                    # 1. Prepare Current Row
                    current_df = input_df[target_cols].copy()
                    current_df.index = ['Current Status']
                    
                    # 2. Prepare Plan Rows
                    plans_df = cf_df[target_cols].copy()
                    plans_df.index = [f'Plan #{i+1}' for i in range(len(plans_df))]
                    
                    # 3. Combine Vertical Stack
                    comparison_df = pd.concat([current_df, plans_df])
                    
                    # 4. Rename Columns
                    comparison_df.rename(columns=friendly_names, inplace=True)
                    
                    # --- 4. DISPLAY ---
                    st.markdown("#### Select a Strategy")
                    st.write("Compare your current vitals (top row) against 3 alternative healthy profiles.")
                    
                    # We use style to highlight the 'Plans' to distinguish them from 'Current'
                    def highlight_plans(row):
                        if 'Plan' in row.name:
                            return ['background-color: #e3f2fd']*len(row)
                        return ['']*len(row)

                    st.dataframe(
                        comparison_df.style.apply(highlight_plans, axis=1).format("{:.1f}"),
                        use_container_width=True
                    )
                    
                    # --- 5. NARRATIVE RECOMMENDATION ---
                    # Calculate Easiest Path (Euclidean Distance)
                    current_vals = current_df.values[0]
                    distances = []
                    
                    for i in range(len(plans_df)):
                        plan_vals = plans_df.iloc[i].values
                        dist = np.linalg.norm(current_vals - plan_vals)
                        distances.append(dist)
                    
                    best_idx = np.argmin(distances)
                    
                    st.success(f"""
                    💡 **AI Recommendation:** **Plan #{best_idx+1}** is the statistically easiest path. 
                    It requires the smallest total change to your current numbers.
                    """)

                except Exception as e:
                    st.warning("Could not generate specific plans. Please consult a specialist.")
                    # st.error(e)

    # --- TAB 3: REGULATOR (Fairness & Compliance Audit) ---
    with tab_admin:
        st.markdown("### 🏛️ Regulatory Compliance Dashboard")
        st.info("This interface facilitates a two-tier audit: (1) System-Wide Fairness Verification and (2) Specific Decision Auditing.")

        # ==========================================
        # TIER 1: SYSTEM-WIDE SAFETY (Global View)
        # ==========================================
        st.markdown("#### 1. System-Wide Safety Check (Global Bias Audit)")
        st.write("Does the model *generally* rely on protected attributes (Age/Gender) across the entire population?")

        with st.spinner("Generating Global Fairness Audit..."):
            # Optimization: Cache global SHAP values in session state to avoid re-calc
            if 'global_shap_values' not in st.session_state:
                # We use a sample of 500 rows for speed
                sample_data = train_data.sample(min(500, len(train_data)), random_state=42)
                
                # --- FIX: DROP TARGET COLUMN 'diabetes' ---
                # The model expects 8 features, but sample_data has 9 (including diabetes)
                X_sample = sample_data.drop('diabetes', axis=1, errors='ignore')
                
                global_explainer = shap.TreeExplainer(lgbm_step)
                
                # We pass only X_sample (8 features) to the explainer
                st.session_state.global_shap_values = global_explainer(X_sample)
                st.session_state.global_shap_data = X_sample

            # Retrieve from cache
            global_shap = st.session_state.global_shap_values
            display_data = st.session_state.global_shap_data
            
            # Handle dimensions for binary classification (LightGBM)
            if len(global_shap.shape) == 3:
                global_shap_plot = global_shap[:, :, 1]
            else:
                global_shap_plot = global_shap

            # Plotting the Summary Plot
            fig_global, ax_global = plt.subplots(figsize=(10, 5))
            shap.summary_plot(global_shap_plot, display_data, show=False, plot_size=(10,5))
            st.pyplot(fig_global)
            
            # Detailed Interpretation for Regulators
            st.markdown("""
            <div style="background-color: #f1f8e9; padding: 15px; border-radius: 5px; font-size: 14px;">
                <strong>🔍 Auditor's Guide: How to read this plot</strong>
                <ul style="margin-bottom: 0;">
                    <li><strong>Rank Order (Y-Axis):</strong> Features at the top are the most important. Verify that <em>HbA1c</em> and <em>Glucose</em> are at the top.</li>
                    <li><strong>Bias Check (X-Axis):</strong> Look at <strong>Gender</strong>. 
                        <ul>
                            <li>If the dots are clustered tightly around the center line (0.0), Gender has <strong>zero impact</strong> on the model.</li>
                            <li>If the dots spread wide to the left and right, the model is using Gender heavily.</li>
                        </ul>
                    </li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # ==========================================
        # TIER 2: SPECIFIC DECISION AUDIT (Local View)
        # ==========================================
        st.markdown(f"#### 2. Specific Decision Audit (Patient #{int(input_df.index[0])})")
        st.write("Quantifying the influence of 'Protected Attributes' vs 'Actionable Clinical Data'.")
        
        # 1. Define Feature Groups (Corrected for Actionability)
        # Immutable/Protected: Cannot be changed by the patient (typically Age, Gender, Ethnicity)
        protected_attrs = ['gender', 'age'] 
        
        # Actionable/Clinical: Can be improved via treatment or lifestyle (Labs, Weight, Vitals)
        actionable_attrs = ['HbA1c_level', 'blood_glucose_level', 'bmi', 'hypertension', 'heart_disease', 'smoking_history']
        
        # 2. Calculate Percentages based on Absolute Impact
        abs_vals = np.abs(single_explanation.values)
        total_influence = np.sum(abs_vals)
        feature_names = input_df.columns.tolist()
        
        # Summing weights safely
        protected_score = sum(abs_vals[feature_names.index(c)] for c in protected_attrs if c in feature_names)
        actionable_score = sum(abs_vals[feature_names.index(c)] for c in actionable_attrs if c in feature_names)
        
        protected_pct = (protected_score / total_influence) * 100
        actionable_pct = (actionable_score / total_influence) * 100
        
        # Isolate Gender for Strict Bias Check
        try:
            gender_idx = feature_names.index('gender')
            gender_pct = (abs_vals[gender_idx] / total_influence) * 100
        except ValueError:
            gender_pct = 0.0

        # 3. Dynamic Conclusion Logic
        if actionable_pct >= protected_pct:
            audit_verdict = "CLINICALLY SOUND"
            verdict_color = "#2e7d32" # Green
            primary_driver = "Actionable Clinical Data"
            driver_details = "(Labs/Vitals)"
            model_role = "pathology detector"
            conclusion_text = (
                f"The model's decision is driven primarily by <strong>{primary_driver}</strong> {driver_details}. "
                f"The influence of protected attributes is limited ({protected_pct:.1f}%), supporting the conclusion "
                f"that the model is acting as a valid {model_role}."
            )
        else:
            audit_verdict = "DEMOGRAPHIC RELIANCE"
            verdict_color = "#ef6c00" # Orange
            primary_driver = "Immutable Demographics"
            driver_details = "(Age/Gender)"
            model_role = "demographic profiler"
            conclusion_text = (
                f"⚠️ <strong>Caution:</strong> The model is driven primarily by <strong>{primary_driver}</strong> {driver_details}. "
                f"While statistically valid, this indicates the model is functioning more as a {model_role} "
                f"than assessing immediate physiological biomarkers."
            )

        # 4. Strict Gender Bias Override
        if gender_pct > 5.0:
            audit_verdict = "POTENTIAL GENDER BIAS"
            verdict_color = "#c62828" # Red
            bias_note = f"<br><br><strong>CRITICAL ALERT:</strong> Gender alone accounts for {gender_pct:.1f}% of the decision."
            conclusion_text += bias_note

        # 5. Generate Professional Audit Report
        st.markdown(f"""
        <div style="border: 1px solid #cfd8dc; border-radius: 5px; overflow: hidden;">
            <div style="background-color: #eceff1; padding: 10px 20px; border-bottom: 1px solid #cfd8dc;">
                <strong>📄 Algorithmic Accountability Report</strong>
            </div>
            <div style="padding: 20px; background-color: white;">
                <table style="width:100%">
                    <tr>
                        <td style="padding-bottom: 10px;"><strong>Audit Status:</strong></td>
                        <td style="padding-bottom: 10px;"><span style="color: {verdict_color}; font-weight:bold; font-size: 1.1em;">{audit_verdict}</span></td>
                    </tr>
                    <tr>
                        <td style="padding-bottom: 10px;"><strong>Primary Drivers:</strong></td>
                        <td style="padding-bottom: 10px;">{primary_driver} ({actionable_pct if actionable_pct > protected_pct else protected_pct:.1f}%)</td>
                    </tr>
                    <tr>
                        <td style="padding-bottom: 10px;"><strong>Immutable/Protected:</strong></td>
                        <td style="padding-bottom: 10px;">{protected_pct:.1f}% (Age + Gender)</td>
                    </tr>
                     <tr>
                        <td><strong>Gender Sensitivity:</strong></td>
                        <td>{gender_pct:.2f}%</td>
                    </tr>
                </table>
                <hr>
                <p style="font-size: 0.95em; color: #333;">
                <strong>Conclusion:</strong><br>
                {conclusion_text}
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)
     
else:
    st.info("👈 Waiting for patient data input...")