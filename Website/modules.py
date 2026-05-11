import pandas as pd
import os
import joblib
import ast
import numpy as np
loaded_model1 = joblib.load("./Models/CTG/Missing/multioutput_regressor.sav")

def loadCTGModels():
    models = ["RFC", "KNN", "NBA", "NBA"]
    nspModelsPath = []
    classModelsPath = []
    for model in models:
        temp = f"./Models/CTG/{model}/"
        nspModelsPath += [[temp + "NSP/"+ i for i in os.listdir(f"{temp}/NSP/")]]
        classModelsPath += [[temp + "CLASS/" + i for i in os.listdir(f"{temp}/CLASS/")]]
    # print(nspModelsPath, classModelsPath)
    return (nspModelsPath, classModelsPath)

def preProcessdata():
    df = pd.read_csv("./Models/CTG/selection.csv")
    nspdata = df[['Algorithms', 'NSP_Features']]
    classdata = df[['Algorithms', 'CLASS_Features']]
    nspdata = nspdata.set_index("Algorithms")
    classdata = classdata.set_index("Algorithms")
    nspdata = nspdata['NSP_Features'].to_dict()
    classdata = classdata['CLASS_Features'].to_dict()
    for key, value in nspdata.items():
        nspdata[key] = ast.literal_eval(value)
    for key, value in classdata.items():
        classdata[key] = ast.literal_eval(value)
    return (nspdata, classdata)

def runNSP(feature_values, nspdata):
    modeltype = ["RFC"] #, "KNN", "NBA", "ANN"]
    gentype = ["DEAP", "MOGA", "GWO", "FPA", "IA", "BAT", "ABC"]
    # path = f"./Models/CTG/{modelname}/NSP/"
    total = []
    for model in modeltype:
        for gene in gentype:
            index = nspdata[gene]
            indices = [i for i, x in enumerate(index) if x == 1]
            selected = [feature_values[i] for i in indices]
            selected = np.array(selected).reshape(1, -1)
            # selected = feature_values[indices]
            temp = f"./Models/CTG/{model}/NSP/{gene}.sav"
            loaded_model = joblib.load(temp)
            pred = loaded_model.predict(selected)
            # print(pred.tolist())
            total.append(pred.tolist()[0])
    return total

def runCLASS(feature_values, classdata):
    modeltype = ["RFC"] #, "KNN", "NBA", "ANN"]
    gentype = ["DEAP", "MOGA", "GWO", "FPA", "IA", "BAT", "ABC"]
    # path = f"./Models/CTG/{modelname}/NSP/"
    total = []
    for model in modeltype:
        for gene in gentype:
            index = classdata[gene]
            indices = [i for i, x in enumerate(index) if x == 1]
            selected = [feature_values[i] for i in indices]
            selected = np.array(selected).reshape(1, -1)
            # selected = feature_values[indices]
            temp = f"./Models/CTG/{model}/CLASS/{gene}.sav"
            loaded_model = joblib.load(temp)
            pred = loaded_model.predict(selected)
            # print(pred.tolist())
            total.append(pred.tolist()[0])
    return total

def predictctg(features):
    # nspmodels, classmodels = loadCTGModels()
    nspdata, classdata = preProcessdata()
    nsppred = runNSP(features, nspdata)
    temp1 = [nsppred.count(i) for i in range(1, 4)]
    
    classpred = runCLASS(features, classdata)
    temp2 = [classpred.count(i) for i in range(1, 11)]
    return (temp1.index(max(temp1)) + 1, temp2.index(max(temp2)) + 1)
    
def predictval(features):
    features = features[:7] + features[10:]
    features = [float(i) for i in features]
    print(features)
    y_pred = loaded_model1.predict([features])
    return y_pred[0]
    
if __name__ == "__main__":    
    # predictctg([126,0.007,0,0.003,0,0,0,48,0.7,0,6.4,37,118,155,2,0,133,135,135,6,0])
    predictval([126,0.007,0,0.003,0,0,0,48,0.7,0,6.4,37,118,155,2,0,133,135,135,6,0])
    