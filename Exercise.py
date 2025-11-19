import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score




def test_model(name, model, train_data, test_data, trainlabels, testlabels):
    model.fit(train_data, trainlabels)
    trainpred = model.predict(train_data)
    test_pred = model.predict(test_data)
    print(f'---------{name}-------')
    print(f'Accuracy on train {accuracy_score(trainlabels, trainpred)}')
    print(f'F1_score on train {f1_score(trainlabels, trainpred)}')
    print(f'Accuracy on test {accuracy_score(testlabels, test_pred)}')
    print(f'F1 on test {f1_score(testlabels, test_pred)}')
    

def transform_data(df):
    for column in df.columns:
        if df[column].dtype == object:
            le = LabelEncoder()
            df[column] = le.fit_transform(df[column])

def split_dataset(df):
    X_train, X_test, Y_train, Y_test= train_test_split(df.drop('HeartDisease', axis=1), df['HeartDisease'], test_size=0.25,stratify=df['HeartDisease'], random_state=42)
    list_datas = [X_train, X_test, Y_train, Y_test]
    return list_datas


def main(): 
    df = pd.read_csv('heart.csv')
    transform_data(df)
    X_train, X_test, Y_train,Y_test = split_dataset(df)
        
    models = {'Dummy' : DummyClassifier(strategy='most_frequent'),
                'Decision Tree' :  DecisionTreeClassifier(),
                'KNN' : KNeighborsClassifier() }
        
    for name, model in models.items():
        test_model(name, model, X_train, X_test, Y_train,Y_test)


if __name__ == '__main__' :
    main()
    