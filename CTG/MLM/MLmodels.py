## Machine Learning Models 

import numpy as np
import math
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import precision_score, f1_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import ast


# Common function that is needed for Machine Learning Models
class Basic():

    def report(self):
        print(f"Dataset : {self.classify} Dataset")
        print(f"Machine Learning Model : {self.name}")
        print(f"Algorithm : {self.algo}")
        print(f"Accuracy : {self.accuracy}")
        print(f"F1 - Score : {self.f1}")
        print(f"Precision : {self.prec}")
        

# Implementation of KNN


class KNN(Basic):

    def __init__(self, dataset, features, algo, classify):
        features = ast.literal_eval(features)
        indicies = [index for index, value in enumerate(features) if value == 1]
        self.name = "K - Nearest Neighbour"
        self.pathname = "KNN"
        self.X = dataset.iloc[:,:-1]
        self.X = self.X.iloc[:, indicies]
        self.y = dataset.iloc[:, -1]
        self.algo = algo
        self.classify = classify
        self.k = int(math.sqrt(len(self.X)))
        if self.k%2 == 0:
            self.k += 1

    def run(self, test_size=0.2, randomstate=0):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=randomstate)
        X_test = np.ascontiguousarray(X_test)
        self.knn = KNeighborsClassifier(n_neighbors=self.k)
        self.knn.fit(X_train, y_train)
        y_pred = self.knn.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        self.matrix = confusion_matrix(y_test, y_pred)
        self.data = classification_report(y_test, y_pred)
        self.prec = precision_score(y_test, y_pred, average = 'weighted')
        self.f1 = f1_score(y_test, y_pred, average = 'weighted')
        
    def save_model(self, path="./models"):
        model_filename = f"{path}/{self.pathname}/{self.classify}/{self.algo}.sav"
        joblib.dump(self.knn, model_filename)

# Implementation of Random Forest Classifier


class RFC(Basic):

    def __init__(self, dataset, features, algo, classify):
        features = ast.literal_eval(features)
        self.name = "Random Forest"
        self.pathname = "RFC"
        indicies = [index for index, value in enumerate(features) if value == 1]
        self.X = dataset.iloc[:,:-1]
        self.X = self.X.iloc[:, indicies]
        self.y = dataset.iloc[:, -1]
        self.algo = algo
        self.classify = classify

    def run(self, n_estimators=1000, randomstate=0):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=randomstate)
        self.rf = RandomForestClassifier(
            n_estimators=n_estimators, random_state=randomstate)
        self.rf.fit(X_train, y_train)
        y_pred = self.rf.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        self.matrix = confusion_matrix(y_test, y_pred)
        self.data = classification_report(y_test, y_pred)
        self.prec = precision_score(y_test, y_pred, average = 'weighted')
        self.f1 = f1_score(y_test, y_pred, average = 'weighted')
    
    def save_model(self, path="./models"):
        model_filename = f"{path}/{self.pathname}/{self.classify}/{self.algo}.sav"
        joblib.dump(self.rf, model_filename)

# Implementation of Artificial Neural Network


class ANN(Basic):

    def __init__(self, dataset, features, algo, classify):
        features = ast.literal_eval(features)
        self.name = "Artificial Neural Networks"
        self.pathname = "ANN"
        indicies = [index for index, value in enumerate(features) if value == 1]
        self.X = dataset.iloc[:,:-1]
        self.X = self.X.iloc[:, indicies]
        self.y = dataset.iloc[:, -1]
        self.algo = algo
        self.classify = classify

    def run(self, hidden_layers=(50,), max_iter=1000):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, random_state=1)
        self.mlp = MLPClassifier(
            hidden_layer_sizes=hidden_layers, max_iter=max_iter)
        self.mlp.fit(X_train, y_train)
        y_pred = self.mlp.predict(X_test)
        accuracy = self.mlp.score(X_test, y_test)
        matrix = confusion_matrix(y_test, y_pred)
        data = classification_report(y_test, y_pred)
        self.accuracy = self.mlp.score(X_test, y_test)
        self.matrix = confusion_matrix(y_test, y_pred)
        self.data = classification_report(y_test, y_pred)
        self.prec = precision_score(y_test, y_pred, average = 'weighted')
        self.f1 = f1_score(y_test, y_pred, average = 'weighted')
        
    def save_model(self, path="./models"):
        model_filename = f"{path}/{self.pathname}/{self.classify}/{self.algo}.sav"
        joblib.dump(self.mlp, model_filename)

# Implementation of Naive Bayes for Classification


class NBA(Basic):

    def __init__(self, dataset, features, algo, classify):
        features = ast.literal_eval(features)
        self.name = "Naive Bayes"
        self.pathname = "NBA"
        indicies = [index for index, value in enumerate(features) if value == 1]
        self.X = dataset.iloc[:,:-1]
        self.X = self.X.iloc[:, indicies]
        self.y = dataset.iloc[:, -1]
        self.algo = algo
        self.classify = classify

    def run(self):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, random_state=1)
        self.gnb = GaussianNB()
        self.gnb.fit(X_train, y_train)
        y_pred = self.gnb.predict(X_test)
        self.accuracy = self.gnb.score(X_test, y_test)
        self.matrix = confusion_matrix(y_test, y_pred)
        self.data = classification_report(y_test, y_pred)
        self.prec = precision_score(y_test, y_pred, average = 'weighted')
        self.f1 = f1_score(y_test, y_pred, average = 'weighted')
        
    def save_model(self, path="./models"):
        model_filename = f"{path}/{self.pathname}/{self.classify}/{self.algo}.sav"
        joblib.dump(self.gnb, model_filename)


# Implementaiton of Support Vecotr Machine for Classification
class SVM(Basic):

    def __init__(self, dataset, features, algo, classify):
        features = ast.literal_eval(features)
        indicies = [index for index, value in enumerate(features) if value == 1]
        self.X = dataset.iloc[:,:-1]
        self.name = "Support Vector Machine"
        self.pathname = "SVM"
        self.X = self.X.iloc[:, indicies]
        self.y = dataset.iloc[:, -1]
        self.algo = algo
        self.classify = classify

    def run(self, kernel="linear", C_=1):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, random_state=1)
        self.svc = SVC(kernel=kernel, C=C_)
        self.svc.fit(X_train, y_train)
        y_pred = self.svc.predict(X_test)
        self.accuracy = self.svc.score(X_test, y_test)
        self.matrix = confusion_matrix(y_test, y_pred)
        self.data = classification_report(y_test, y_pred)
        self.prec = precision_score(y_test, y_pred, average = 'weighted')
        self.f1 = f1_score(y_test, y_pred, average = 'weighted')
        
    def save_model(self, path="./models"):
        model_filename = f"{path}/{self.pathname}/{self.classify}/{self.algo}.sav"
        joblib.dump(self.svc, model_filename)
