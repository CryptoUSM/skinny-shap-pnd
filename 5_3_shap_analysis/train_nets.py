import SKINNY as cipher
import tensorflow as tf
import os
import numpy as np
import random



from pickle import dump

from keras.callbacks import ModelCheckpoint, LearningRateScheduler
from keras.models import Model
#from keras.optimizers import Adam
from keras.layers import Dense, Conv1D, Input, Reshape, Permute, Add, Flatten, BatchNormalization, Activation
from keras import backend as K
from keras.regularizers import l2
from keras import callbacks
from tensorflow.keras.callbacks import EarlyStopping

bs = 5000;
wdir = './freshly_trained_nets/'
SEED = 0

def cyclic_lr(num_epochs, high_lr, low_lr):
  res = lambda i: low_lr + ((num_epochs-1) - i % num_epochs)/(num_epochs-1) * (high_lr - low_lr);
  return(res);

def make_checkpoint(datei):
  res = ModelCheckpoint(datei, monitor='val_loss', save_best_only = True);
  return(res);
  
def set_seeds(seed=SEED):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    np.random.seed(seed)

#make residual tower of convolutional blocks
def make_resnet(num_blocks=16, num_filters=32, num_outputs=1, d1=64, d2=64, word_size=4, ks=3,depth=5, reg_param=0.0001, final_activation='sigmoid'):
  #Input and preprocessing layers
  inp = Input(shape=(16*4*2,));
  #rs = Reshape((2 * num_blocks, word_size))(inp);
  rs = Reshape((2 , 64))(inp);
  #num_filters = 32 #64
  perm = Permute((2,1))(rs);
  #add a single residual layer that will expand the data to num_filters channels
  #this is a bit-sliced layer
  conv0 = Conv1D(num_filters, kernel_size=1, padding='same', kernel_regularizer=l2(reg_param))(perm);
  conv0 = BatchNormalization()(conv0);
  conv0 = Activation('relu')(conv0);
  #add residual blocks
  shortcut = conv0;
  for i in range(depth):
    conv1 = Conv1D(num_filters, kernel_size=ks, padding='same', kernel_regularizer=l2(reg_param))(shortcut);
    conv1 = BatchNormalization()(conv1);
    conv1 = Activation('relu')(conv1);
    conv2 = Conv1D(num_filters, kernel_size=ks, padding='same',kernel_regularizer=l2(reg_param))(conv1);
    conv2 = BatchNormalization()(conv2);
    conv2 = Activation('relu')(conv2);
    shortcut = Add()([shortcut, conv2]);
  #add prediction head
  flat1 = Flatten()(shortcut);
  dense1 = Dense(d1,kernel_regularizer=l2(reg_param))(flat1);
  dense1 = BatchNormalization()(dense1);
  dense1 = Activation('relu')(dense1);
  dense2 = Dense(d2, kernel_regularizer=l2(reg_param))(dense1);
  dense2 = BatchNormalization()(dense2);
  dense2 = Activation('relu')(dense2);
  out = Dense(num_outputs, activation=final_activation, kernel_regularizer=l2(reg_param))(dense2);
  model = Model(inputs=inp, outputs=out);
  return(model);

def train_distinguisher(num_epochs,diff = (0,0,0,0x0001), num_rounds=7, depth=1,mode=1):
    #create the network
    if num_rounds <= 5:
        net = make_resnet(depth=depth, reg_param=10**-5,num_filters=32);
    else :
        net = make_resnet(depth=depth, reg_param=10**-5,num_filters=64);
    net.compile(optimizer='adam',loss='mse',metrics=['acc']);
    
    
    if mode == 1:
        #baseline(fake) training data
        X, Y = cipher.make_train_data(10**6,num_rounds,diff,1);
        X_eval, Y_eval = cipher.make_train_data(10**5, num_rounds,diff,1);
    
    elif mode == 2 or mode == 3:
        #generate training and validation data
        X, Y = cipher.real_differences_data(10**6,num_rounds,diff,1,mode);
        X_eval, Y_eval = cipher.real_differences_data(10**5, num_rounds,diff,1,mode);
    
    
    #set up model checkpoint
    check = make_checkpoint(wdir+'best'+str(num_rounds)+'depth'+str(depth)+'.h5');
    #create learnrate schedule
    lr = LearningRateScheduler(cyclic_lr(10,0.002, 0.0001));
    
    #earlystopping = callbacks.EarlyStopping(monitor ="val_loss",  mode ="min", patience = 5, restore_best_weights = True);
    earlystopping = callbacks.EarlyStopping(monitor='val_loss',patience=10,min_delta=0.0001,mode='min',verbose=1,restore_best_weights=True);
    
    #train and evaluate
    h = net.fit(X,Y,epochs=num_epochs,batch_size=bs,validation_data=(X_eval, Y_eval), callbacks=[lr,check,earlystopping]);
    np.save(wdir+'h'+str(num_rounds)+'r_depth'+str(depth)+'.npy', h.history['val_acc']);
    np.save(wdir+'h'+str(num_rounds)+'r_depth'+str(depth)+'.npy', h.history['val_loss']);
    dump(h.history,open(wdir+'hist'+str(num_rounds)+'r_depth'+str(depth)+'.p','wb'));
    print("Best validation accuracy: ", np,max(h.history['val_acc']));
    return(net, h,X, Y, X_eval, Y_eval);
