
import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pickle
import warnings
warnings.filterwarnings("ignore")

# --- Constants (must match training) ---
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.3
LOOKBACK = 12 # This constant is used in create_single_sequence and must be defined here
CAT_COLS = ['oxygen_device', 'gender', 'admission_type'] # Used in preprocess_input

# --- Model Definition (must match training) ---
class DeteriorationLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :])   # take last timestep
        return out

# --- Device Setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load Pre-trained Assets ---
@st.cache_resource
def load_assets():
    # Load scaler
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)

    # Load feature columns
    with open('feature_cols.pkl', 'rb') as f:
        feature_cols = pickle.load(f)

    # Load positive class weight (if needed for metrics/loss)
    with open('pos_weight.pkl', 'rb') as f:
        pos_weight = pickle.load(f)

    # Instantiate model with correct input size
    input_size = len(feature_cols)
    model = DeteriorationLSTM(input_size, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, dropout=DROPOUT).to(device)

    # Load model state dict
    model.load_state_dict(torch.load('best_hospital_deterioration_lstm.pth', map_location=device))
    model.eval() # Set to evaluation mode

    return scaler, feature_cols, pos_weight, model

scaler, feature_cols, pos_weight, model = load_assets()

# --- Preprocessing functions ---
def preprocess_input(input_data_series, scaler, feature_cols):
    # Convert series to DataFrame, ensuring it's a single row
    input_df = pd.DataFrame([input_data_series])

    # Apply one-hot encoding to categorical columns
    input_df_encoded = pd.get_dummies(input_df, columns=CAT_COLS, drop_first=True)

    # Create a template DataFrame with all feature_cols, initialized to 0.0
    # This ensures correct column order and handles missing one-hot encoded columns for new input
    processed_df = pd.DataFrame(0.0, index=input_df_encoded.index, columns=feature_cols)

    # Fill the processed_df with values from the input_df_encoded
    # This will automatically align columns that exist in both
    for col in input_df_encoded.columns:
        if col in processed_df.columns:
            processed_df[col] = input_df_encoded[col]

    # Ensure the order of columns matches feature_cols
    processed_df = processed_df[feature_cols]

    # Scale the processed data
    scaled_input = scaler.transform(processed_df)

    # Return as a flattened NumPy array (for consistency with create_sequences output for single rows)
    return scaled_input.flatten()

def create_single_sequence(current_data, sequence_history, lookback=LOOKBACK):
    if sequence_history is None:
        # For the first entry, create a padded history and then add the current data
        # Pad with zeros for LOOKBACK - 1 steps. current_data.shape[0] is num_features.
        padding = np.zeros((lookback - 1, current_data.shape[0]))
        sequence = np.vstack([padding, current_data])
    else:
        # Append current data and keep only the last 'lookback' entries
        sequence = np.vstack([sequence_history, current_data])
        sequence = sequence[-lookback:]
    return sequence

def predict_deterioration(model, sequence, device):
    model.eval() # Set model to evaluation mode
    with torch.no_grad():
        # Add batch dimension (1, lookback, num_features)
        input_tensor = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0).to(device)
        output = model(input_tensor)
        probability = torch.sigmoid(output).item() # Convert to scalar Python float
    return probability

# --- Streamlit App Layout ---
st.title('Hospital Deterioration Prediction')
st.write('Enter patient data to predict the likelihood of deterioration within the next 12 hours.')

# Maintain a history of inputs for sequence creation
if 'sequence_history' not in st.session_state:
    st.session_state.sequence_history = None

st.sidebar.header('Patient Vitals and Information')

# Input fields
input_data = {}
input_data['hour_from_admission'] = st.sidebar.number_input('Hour from Admission', min_value=0, max_value=71, value=0)
input_data['heart_rate'] = st.sidebar.number_input('Heart Rate', min_value=40.0, max_value=180.0, value=80.0, format="%.2f")
input_data['respiratory_rate'] = st.sidebar.number_input('Respiratory Rate', min_value=8.0, max_value=45.0, value=18.0, format="%.2f")
input_data['spo2_pct'] = st.sidebar.number_input('SpO2 (%)', min_value=70.0, max_value=100.0, value=95.0, format="%.2f")
input_data['temperature_c'] = st.sidebar.number_input('Temperature (C)', min_value=35.0, max_value=41.0, value=37.0, format="%.2f")
input_data['systolic_bp'] = st.sidebar.number_input('Systolic BP', min_value=70.0, max_value=185.0, value=120.0, format="%.2f")
input_data['diastolic_bp'] = st.sidebar.number_input('Diastolic BP', min_value=40.0, max_value=110.0, value=75.0, format="%.2f")
input_data['oxygen_device'] = st.sidebar.selectbox('Oxygen Device', ['none', 'nasal', 'mask', 'hfnc', 'niv'])
input_data['oxygen_flow'] = st.sidebar.number_input('Oxygen Flow', min_value=0.0, max_value=60.0, value=0.0, format="%.2f")
input_data['mobility_score'] = st.sidebar.number_input('Mobility Score', min_value=0, max_value=4, value=2)
input_data['nurse_alert'] = st.sidebar.selectbox('Nurse Alert', [0, 1])
input_data['wbc_count'] = st.sidebar.number_input('WBC Count', min_value=2.0, max_value=30.0, value=8.0, format="%.2f")
input_data['lactate'] = st.sidebar.number_input('Lactate', min_value=0.5, max_value=8.0, value=1.5, format="%.2f")
input_data['creatinine'] = st.sidebar.number_input('Creatinine', min_value=0.4, max_value=4.5, value=1.0, format="%.2f")
input_data['crp_level'] = st.sidebar.number_input('CRP Level', min_value=0.0, max_value=250.0, value=20.0, format="%.2f")
input_data['hemoglobin'] = st.sidebar.number_input('Hemoglobin', min_value=7.0, max_value=17.0, value=13.0, format="%.2f")
input_data['sepsis_risk_score'] = st.sidebar.number_input('Sepsis Risk Score', min_value=0.01, max_value=1.0, value=0.5, format="%.2f")
input_data['age'] = st.sidebar.number_input('Age', min_value=18, max_value=90, value=50)
input_data['gender'] = st.sidebar.selectbox('Gender', ['M', 'F'])
input_data['comorbidity_index'] = st.sidebar.number_input('Comorbidity Index', min_value=0, max_value=8, value=3)
input_data['admission_type'] = st.sidebar.selectbox('Admission Type', ['Elective', 'Transfer', 'ED'])


def reset_history():
    st.session_state.sequence_history = None
    st.success("Patient history reset!")


if st.sidebar.button('Add Data Point and Predict'):
    # Preprocess current input
    current_processed_data = preprocess_input(pd.Series(input_data), scaler, feature_cols)

    # Update sequence history
    st.session_state.sequence_history = create_single_sequence(
        current_processed_data,
        st.session_state.sequence_history,
        lookback=LOOKBACK
    )

    # Make prediction only if enough data points are collected
    if st.session_state.sequence_history.shape[0] == LOOKBACK:
        st.subheader('Prediction Results')
        probability = predict_deterioration(model, st.session_state.sequence_history, device)
        st.metric("Probability of Deterioration in Next 12h", f"{probability:.2%}")

        if probability > 0.5: # Example threshold, can be tuned
            st.error("HIGH risk of deterioration!")
        else:
            st.success("LOW risk of deterioration.")

        st.write('Disclaimer: This prediction is for informational purposes only and should not replace professional medical advice.')
    else:
        st.warning(f"Collecting data points... Need {LOOKBACK - st.session_state.sequence_history.shape[0]} more.")

# Button to reset history
st.sidebar.button('Reset Patient History', on_click=reset_history)
