* python = 3.6
* pytorch = 1.10.2
* opencv-python = 3.4.2
* pandas = 1.1.5
* scikit-learn = 0.24.


# Build directories

First of all, you should choose a directory for this project and create some empty directories as below.

```
.
├─codes
├─data
│  └─HC18_dataset
│
├─models
└─results
```


Then copy  the python scripts in this repository into "/codes/", and download HC18(https://hc18.grand-challenge.org/). dataset into "/data/HC18_dataset/".


## Preprocessing 

The original HC18 dataset need to be preprocessed firstly before training and testing. Only the data of training_set is used because the labels of HC18 test set are not provided. We firstly crop the images to the same size of 768*512. Then divide the data of original training_set with the ratio of 8:2 to create train and validation set in this project. Finally, several data augumentation processes are performed to obtain more data for model training. 

```python
python preprocess.py
```



## Training

Create a deep neural network for fetal ultrasound segmentation and then train the network using augumentation training set from preprocessing. The trained model will be save in **".../models/"**

```pythpon
python train.py
```



## Prediction

Using the trained mode to predict on validation set. The prediction results will be saved in ".../results/predictions/". Illustration of prediction result is as below.

```python
python predict.py
```


## Postprocessing

The prediction results need to be postprocessing to obtain final head circumference. First, max connected component extraction and edge detection are perform to obtain the fetal contour. The results will be saved in ".../results/predictions_edge"

```python
python postprocess.py
```

## Ellipse fitting

Least square method is used to fit edge images into ellipse and the ellipse parameters are saved in ".../results/ellip_params.csv". Five ellipse parameters are defined as below.

```python
python ellip_fit.py
```


## Visualization

Ellipse fitting result can be visually presented by executed ".../codes/visualization.py".

```python
python visualization.py
```

## Evaluation

Four evaluation metrics can be calculated includingmean difference, mean absolule difference, mean dice coeffient and mean hausdorff distance. The results will be saved in **".../results/eval_results.csv"**

```python
python evaluation.py
```






