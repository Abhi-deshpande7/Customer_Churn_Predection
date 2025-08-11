from Importing_Libraries import *
import os

# Use relative path and add error handling for file operations
data_file = 'Telco_Churn.csv'
try:
    # Try current directory first, then common data directories
    if os.path.exists(data_file):
        data = pd.read_csv(data_file)
    elif os.path.exists(f'data/{data_file}'):
        data = pd.read_csv(f'data/{data_file}')
    elif os.path.exists(f'../data/{data_file}'):
        data = pd.read_csv(f'../data/{data_file}')
    else:
        raise FileNotFoundError(f"Could not find {data_file} in expected locations")
except FileNotFoundError as e:
    print(f"Error: {e}")
    print("Please ensure the Telco_Churn.csv file is in the current directory or data/ subdirectory")
    # Create sample data for demonstration if file not found
    from sklearn.datasets import make_classification
    X_sample, y_sample = make_classification(n_samples=1000, n_features=3, n_redundant=0, 
                                           n_informative=3, n_clusters_per_class=1, random_state=42)
    data = pd.DataFrame(X_sample, columns=['tenure', 'MonthlyCharges', 'TotalCharges'])
    data['Churn'] = y_sample
    print("Using generated sample data for demonstration")
# Define columns to drop with validation
columns_to_drop = ['customerID','gender', 'Contract', 'SeniorCitizen',
                   'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
                   'InternetService', 'OnlineSecurity', 'OnlineBackup',  # Removed duplicate 'InternetService'
                   'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                   'PaperlessBilling', 'PaymentMethod']

# Only drop columns that actually exist in the dataset to avoid KeyError
existing_columns_to_drop = [col for col in columns_to_drop if col in data.columns]
if existing_columns_to_drop:
    df = data.drop(columns=existing_columns_to_drop)
    print(f"Dropped columns: {existing_columns_to_drop}")
else:
    df = data.copy()
    print("No specified columns found to drop, using all available columns")
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['MonthlyCharges'] = pd.to_numeric(df['MonthlyCharges'], errors='coerce')
df['tenure'] = df['tenure'].astype(float)
le = LabelEncoder()
binary_columns = ['Churn']
for column in binary_columns:
    df[column] = le.fit_transform(df[column])
print(df['Churn'].value_counts())