import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


data=pd.read_csv('heart_disease_data.csv', encoding='latin1')

data.head()

data.shape

data.isnull().sum()

x=data.drop(columns='target',axis=1)
y=data['target']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,stratify=y,random_state=2)

model=LogisticRegression()
model.fit(x_train,y_train)

x_train_pred=model.predict(x_train)
acc=accuracy_score(x_train_pred,y_train)
print(acc)

x_test_pred=model.predict(x_test)
acc=accuracy_score(x_test_pred,y_test)
print(acc)


user_input = input(f"Enter {len(x.columns)} numeric values separated by spaces: ")

# Convert input string to a list of floats
a = [float(i) for i in user_input.strip().split()]

# Check if user entered correct number of values
if len(a) != len(x.columns):
    print(f"Error: You must enter exactly {len(x.columns)} values.")
else:
    # Convert to numpy array and reshape for model
    b = np.asarray(a).reshape(1, -1)

    # Convert to DataFrame with same columns as training data
    b = pd.DataFrame(data=b, columns=x.columns)

    # Make prediction
    prediction = model.predict(b)

    # Print result
    if prediction[0] == 0:
        print('No Heart Disease')
    else:
        print('Heart Disease')
