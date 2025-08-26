from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
'''
from pprint import pprint
print('Parameters currently in use:\n')
pprint(model.get_params())
'''

import pandas as pd
#import dataset
df = pd.read_csv(r'Data_files\Cleansed\Clean_Train.csv')

X = df.drop(columns=['Class'])
y = df['Class']


model.set_params(
    l1_ratio=0.0, # l1_ratio=0 equivalent to l2 regularisation
)

'''Split into train and test'''
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2) # random_state=42

# I decided against scaling the features as we did see that the first few features have much greater means to the rest of the features

'''Fitting Model'''
model.fit(X_train, y_train)

'''Get model Predictions'''
predictions = model.predict(X_test)

'''Accuracy Measurements'''
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
#in doc under accuracy
accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy:.2f}")

print("Classification Report:")
print(classification_report(y_test, predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))