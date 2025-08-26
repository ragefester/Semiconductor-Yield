'''import data'''
import pandas as pd
#import dataset
df = pd.read_csv(r'Data_files\Cleansed\Clean_Train.csv')

'''Define Target and Features'''
X = df.drop(columns=['Class'])
y = df['Class']

'''Split into train and test'''
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2) # random_state=42

'''Scaling the Features'''
'''
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
'''
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

'''Fitting Model'''
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

'''Get model Predictions'''
predictions = model.predict(X_test_scaled)

'''Accuracy Measurements'''
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
#in doc under accuracy
accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy:.2f}")

print("Classification Report:")
print(classification_report(y_test, predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))