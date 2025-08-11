from Data_Preprocessing import *
X = df.drop(columns=['Churn'])
y = df['Churn']

# Handle missing values before splitting to avoid data leakage
# Use imputation instead of dropping to preserve data and avoid index misalignment
imputer = SimpleImputer(strategy='median')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=27, stratify=y)
#print(X_train.shape, X_test.shape)

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)
y_pred = lr_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)*100
print('Accuracy:')
print((str(round(accuracy,2)))+'%')