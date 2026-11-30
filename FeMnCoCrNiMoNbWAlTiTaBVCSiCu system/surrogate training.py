#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import os
import h5py
from scipy import stats
from sklearn import metrics
import random
from abc import ABC, abstractmethod
from collections import defaultdict
import math
from collections import namedtuple
from numpy import pi,sin,cos
from tensorflow import keras
from tensorflow.compat.v1 import ConfigProto, InteractiveSession
config = ConfigProto()
config.gpu_options.allow_growth=True
session=InteractiveSession(config=config)
import seaborn as sns
from tensorflow.keras import layers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense,Dropout,BatchNormalization,LayerNormalization
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler
import tensorflow as tf

# In[2]:


n_dim=16   #number of dimensions
###########load data
data = pd.read_csv('training_dataset.csv')
data = data.fillna(0)
data = np.array(data)

all_input = data[:,0:n_dim] #element content
all_Z = data[:,n_dim] #property 1

#round
round_num  = 1
round_num2 = round_num-1
round_name = 'Round'+str(round_num)
round_name2 = 'Round'+str(round_num2)
#######################
rollout_round=100#num of steps
n_model=5#number of models
n_model2=20#repeat 20 times, means 5*20 = 100 different models
#######################################################
model_folder = "Results"
# Check if the directory exists
if not os.path.exists(model_folder):
    # If it doesn't exist, create it
    os.makedirs(model_folder)
if not os.path.exists(model_folder+'/'+round_name):
    # If it doesn't exist, create it
    os.makedirs(model_folder+'/'+round_name)
if not os.path.exists(model_folder+'/'+round_name2):
    # If it doesn't exist, create it
    os.makedirs(model_folder+'/'+round_name2)


# In[3]:


#training the performance prediction model
def train_model(X, y,i,model_name):
    ind=index_random[round(i*len(index_random)/n_model):round((1+i)*len(index_random)/n_model)]####1/5 data as test set
    ind2=np.setdiff1d(index_random, ind)
    X_train, X_test, y_train, y_test = X[ind2],X[ind], y[ind2],y[ind]
    X_train = np.expand_dims(X_train, axis=-1)
    X_test = np.expand_dims(X_test, axis=-1)
    model = Sequential()
    model.add(Conv1D(64, kernel_size=3, strides=1, padding='same', activation='elu', input_shape=(n_dim,1)))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.2))
    model.add(Conv1D(32, kernel_size=3, strides=1, padding='same', activation='elu'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.2))
    model.add(Conv1D(16, kernel_size=3, strides=1, padding='same', activation='elu'))
    model.add(Dropout(0.2))
    model.add(Conv1D(8, kernel_size=3, strides=1, padding='same', activation='elu'))
    model.add(Flatten())
    model.add(Dense(128,activation='elu'))
    model.add(Dense(64,activation='elu'))
    model.add(Dense(32,activation='elu'))
    model.add(Dense(1,activation='linear'))
    model.summary()
    optimizer = keras.optimizers.Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=["mean_squared_error"])
    es = EarlyStopping(monitor='val_loss', mode='min', verbose=1,patience=500)
    lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=200, min_lr=1e-6, verbose=1)
    mc = ModelCheckpoint(model_folder+'/'+round_name2+f"/model_{model_name}.h5", monitor='val_loss', mode='min', verbose=1, save_best_only=True)
    history=model.fit(X_train, y_train, validation_data=(X_test, y_test),  batch_size=32, epochs=5000, callbacks=[es,lr,mc])
    model=keras.models.load_model(model_folder+'/'+round_name2+f"/model_{model_name}.h5")
    R2,MAE=mae_r2(model,X_test,y_test)
    ### epoch fig
    plt.figure(figsize=(6,6))
    plt.plot(history.history['loss'], label='Train MSE', color='blue', linestyle='--')
    plt.plot(history.history['val_loss'], label='Test MSE', color='orange', linestyle='--')
    plt.title('MSE vs Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Mean Squared Error (MSE)')
    plt.legend()
    plt.grid(True)
    plt.savefig(model_folder+'/'+round_name+f"/epoch_model{i}.png")
    ###epoch fig
    return model,X_test,y_test,R2,MAE

def custom_loss(y_true, y_pred):
    mse = tf.reduce_mean(tf.square(y_true - y_pred))
    return y_true * mse

def mae_r2(model,X_test,y_test):
    y_pred = model.predict(X_test.reshape(len(X_test),n_dim,1))
    R2=stats.pearsonr(y_pred.reshape(-1), y_test.reshape(-1))[0]
    R2=R2**2
    R2=np.asarray(R2).round(6)
    MAE=metrics.mean_absolute_error(y_test.reshape(-1), y_pred.reshape(-1))
    return R2,MAE

def model_performance(model,X_test,y_test, i):
    perform_list=pd.read_csv(model_folder+'/'+round_name2+'/'+'model_performance_Z.csv')
    y_pred = model.predict(X_test.reshape(len(X_test),n_dim, 1))
    R2=stats.pearsonr(y_pred.reshape(-1), y_test.reshape(-1))[0]
    R2=R2**2
    R2=np.asarray(R2).round(6)
    MAE  = metrics.mean_absolute_error(y_test.reshape(-1), y_pred.reshape(-1))
    MAPE = np.mean(np.abs((y_test.reshape(-1)-y_pred.reshape(-1)) / y_test.reshape(-1))) * 100
    MSE = np.mean((y_test.reshape(-1)-y_pred.reshape(-1))**2)
    RMSE = np.sqrt(np.mean((y_test.reshape(-1)-y_pred.reshape(-1))**2))
    ###plot R2 and MAE of test data
    plt.figure(figsize=(5,5))
    sns.set()
    sns.regplot(x=y_pred, y=y_test, color='k') 
    plt.xlabel('Prediction')
    plt.ylabel('Ground truth')
    plt.title(f'R2: {R2}\nMAE: {MAE}   MAPE: {MAPE}\nMSE: {MSE}   RMSE: {RMSE}')
    plt.savefig(model_folder+'/'+round_name+f"/regplot_model{i}.png")###regplot fig
    y_test = pd.DataFrame(y_test)
    y_test.columns= ['ground truth']
    y_pred = pd.DataFrame(y_pred)
    y_pred.columns= ['pred']
    Metrics = pd.DataFrame([R2,MAE,MAPE,MSE,RMSE])
    Metrics.columns= ['Metrics']
    perform_list2=pd.concat((perform_list,y_test,y_pred,Metrics),axis=1)
    perform_list2.drop([perform_list2.columns[0]],axis=1, inplace=True)
    perform_list2.to_csv(model_folder+'/'+round_name2+'/'+'model_performance_Z.csv')
    return R2,MAE,MAPE,MSE,RMSE


# In[4]:


###emsemble all models to predict
def emsemble_pred1(Z,n_model):#prediction of property 1
    pred_all=0
    for i in range(n_model):
        print("Z shape(ensembel_pred1):", Z.shape)
        temp=models[model_list1[i]].predict(Z.reshape(len(Z),n_dim,1))
        pred_all+=temp
    pred_all/=n_model
    return pred_all 

def emsemble_pred2(Z,n_model):#prediction of property 1
    pred_all=np.zeros((len(Z),0))
    for i in range(n_model):
        print("Z shape(ensembel_pred1):", Z.shape)
        temp=models[model_list1[i]].predict(Z.reshape(len(Z),n_dim,1))
        pred_all=np.concatenate((pred_all,temp.reshape(-1,1)),axis=1)
    return np.concatenate((pred_all,np.mean(pred_all,axis=1).reshape(-1,1), np.var(pred_all,axis=1).reshape(-1,1)),axis=1)

def emsemble_pred3(Z,n_model):#prediction of property 1
    pred_all=np.zeros((len(Z),0))
    for n in range(n_model2):
        for m in range(n_model):
            i = n * n_model + m
            print("Z shape(ensembel_pred):", Z.shape)
            temp=models[model_list1[i]].predict(Z.reshape(len(Z),n_dim,1))
            pred_all=np.concatenate((pred_all,temp.reshape(-1,1)),axis=1)
            
    mean = np.mean(pred_all,axis=1).reshape(-1,1)
    std = np.std(pred_all,axis=1).reshape(-1,1)
    
    return np.concatenate((mean, std), axis=1)



# In[ ]:


####train n models
pd.DataFrame(np.empty(0)).to_csv(model_folder+'/'+round_name2+'/model_performance_Z.csv')
metrics_list=[]

for n in range(n_model2):
    #########slice the data to five parts
    index_random=np.arange(len(all_input))
    random.shuffle(index_random)
    index_random1=index_random[:]
    
    for m in range(n_model):
        i = n * n_model + m
        trytime=0
        model,X_test,y_test,R21,MAE = train_model(all_input, all_Z ,m,f'Z{i}')
        R20=R21
        while trytime < 5:
            trytime+=1
            model1,X_test1,y_test1,R21,MAE1 = train_model(all_input, all_Z ,m,f'Z{i+100}')#train the model of ahc
            if R21>R20:
                R20=R21
                model1.save(model_folder+'/'+round_name2+f"/model_Z{i}.h5")
        model1=keras.models.load_model(model_folder+'/'+round_name2+f"/model_Z{i}.h5")
        R21,MAE1,MAPE,MSE,RMSE=model_performance(model1,X_test1,y_test1, i)#show and save the performance of the model
        metrics_list.append([R21,MAE1,MAPE,MSE,RMSE])


# In[ ]:

####metrics output
metrics_list = np.array(metrics_list)
metrics_list2 = pd.DataFrame(metrics_list)
metrics_list2.columns= ['R2','MAE','MAPE','MSE','RMSE']
metrics_list2.to_csv(model_folder+'/'+round_name2+'/'+'metrics.csv',index = False)


# In[ ]:


####load all models and store in a dict "models"
path = os.getcwd()
name2=path+'/'+model_folder+'/'+round_name2+'/'
models=dict()
model_list1=[]
for i in range(n_model * n_model2):
    modelname = f'model_Z{i}'
    model_list1.append(modelname)
    models[modelname]= keras.models.load_model(name2+modelname+'.h5')
    
    

# In[ ]:


####initial predict
initial_pred = emsemble_pred3(all_input,n_model)

all_initial = np.concatenate((data,initial_pred),axis=1)
all_initial2 = pd.DataFrame(all_initial)
all_initial2.columns= ['Fe','Mn','Co','Cr','Ni','Mo','Nb','W','Al','Ti','Ta','B','V','C','Si','Cu','real SDI','mean','std']
all_initial2.to_csv(model_folder+'/all_initial_pred.csv',index = False)

