import pandas as pd
dataset=pd.read_csv("iris.csv").values

print(dataset.shape)
print(dataset)

data=dataset[:,0:4]
targetdata=dataset[:,4]

print(data)
print(targetdata)

from sklearn.model_selection import train_test_split
train_data,test_data,train_target,test_target=train_test_split(data,targetdata,test_size=0.2)

print(train_data.shape)
print(test_data.shape)

from sklearn.neighbors import KNeighborsClassifier#load sklearn KneibhorCalsification
model=KNeighborsClassifier() #initializing the KNN algorithm to 'model'

model.fit(train_data,train_target)
KNeighborsClassifier()

predicted_target=model.predict(test_data)

print('actual target',test_target)
print('predicrted target',predicted_target)

from sklearn.metrics import accuracy_score
acc=accuracy_score(test_target,predicted_target)
print('Accuracy : ',acc)

import joblib
joblib.dump(model,'KNN-iris.sav')

