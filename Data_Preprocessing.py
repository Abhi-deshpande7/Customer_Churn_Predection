from Importing_Libraries import *
import os
# Build a portable relative path to the dataset so the code works across different machines
csv_path = os.path.join(os.path.dirname(__file__), 'Telco_Churn.csv')
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Dataset file not found at {csv_path}. Please place 'Telco_Churn.csv' in the project directory.")
data = pd.read_csv(csv_path)
df = data.drop(columns=['customerID', 'gender', 'Contract', 'SeniorCitizen',
                        'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                        'InternetService', 'OnlineSecurity', 'OnlineBackup',
                        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                        'PaperlessBilling', 'PaymentMethod'])
df = df
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['MonthlyCharges'] = pd.to_numeric(df['MonthlyCharges'], errors='coerce')
df['tenure'] = df['tenure'].astype(float)
le = LabelEncoder()
binary_columns = ['Churn']
for column in binary_columns:
    df[column] = le.fit_transform(df[column])
print(df['Churn'].value_counts())