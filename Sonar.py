import numpy as np
import pandas as pd
#Loading dataset
sonar = pd.read_csv('sonar data.csv', header=None)
'''#visualization
print(sonar.head())
print(sonar.describe())
print(sonar.value_counts(60))
print(sonar.groupby(60).mean())'''
#Dependent & Independent variable
X= sonar.iloc[:,:-1].values
y = sonar.iloc[:,-1].values
# Splitting dataset in training and test set
from sklearn.model_selection import train_test_split as tts
X_train, X_test, y_train, y_test = tts(X, y,test_size = 0.2, random_state = 0)
#Feature scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)
#Model selection
from sklearn.linear_model import LogisticRegression
classification = LogisticRegression()
classification.fit(X_train, y_train)
#Predicting the results
y_pred = classification.predict(X_test)
#Accuracy and confusion matrix
from sklearn.metrics import accuracy_score,confusion_matrix
accuracy = accuracy_score(y_pred, y_test)
cm = confusion_matrix(y_pred, y_test)
print('Accuracy score :', accuracy)
print('Confusion matrix :',cm)
#Our predictive system
new_data= (0.0790,0.0707,0.0352,0.1660,0.1330,0.0226,0.0771,0.2678,0.5664,0.6609,0.5002,0.2583,0.1650,0.4347,0.4515,0.4579,0.3366,0.4000,0.5325,0.9010,0.9939,0.3689,0.1012,0.0248,0.2318,0.3981,0.2259,0.5247,0.6898,0.8316,0.4326,0.3741,0.5756,0.8043,0.7963,0.7174,0.7056,0.8148,0.7601,0.6034,0.4554,0.4729,0.4478,0.3722,0.4693,0.3839,0.0768,0.1467,0.0777,0.0469,0.0193,0.0298,0.0390,0.0294,0.0175,0.0249,0.0141,0.0073,0.0025,0.0101)
new_data_array = np.array(new_data)
new_data_array = new_data_array.reshape(1,-1)
prediction = classification.predict(new_data_array)
if prediction[0]== 'M':
    print("Mineral found successfully")
else:
    print("Rock")


