import SKINNY as cipher
import tensorflow as tf
import os
import numpy as np
import random
from os import urandom

from pickle import dump

from keras.callbacks import ModelCheckpoint, LearningRateScheduler
from keras.models import Model
#from keras.optimizers import Adam
from keras.layers import Dense, Conv1D, Input, Reshape, Permute, Add, Flatten, BatchNormalization, Activation
from keras import backend as K
from keras.regularizers import l2
from keras import callbacks

bs = 5000;
wdir = './freshly_trained_nets/'
SEED = 0

# Training / validation set sizes (see README for the value used for each table)
# 10**6 / 10**5 reproduce the PND results (Tables 5.6 and 5.7).
N_TRAIN = 10**6
N_EVAL = 10**5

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

def reorganize(X,active = 16, pairs = 1):
    size = active * 4
    for i in range(pairs):
      if i == 0:
        X_temp = X[:,0:size]
      else:
        X_temp = np.concatenate((X_temp,X[:,(i*2)*size:(i*2)*size+size]),axis=1)
    
    for i in range(pairs):
        X_temp = np.concatenate((X_temp,X[:,(i*2+1)*size:(i*2+1)*size+size]),axis=1)
        
    return X_temp
    
  #make residual tower of convolutional blocks
def make_resnet(num_blocks=1, num_filters=32, num_outputs=1, d1=64, d2=64, word_size=64, ks=3,depth=5, reg_param=0.0001, final_activation='sigmoid',active_count=16,pairs = 1):
  print("No. Cells: ",active_count)
  #Input and preprocessing layers
  #inp = Input(shape=(num_blocks * word_size * 2,));
  inp = Input(shape=(active_count*4*2*pairs,))
  print(inp.shape)
  #rs = Reshape((2 * num_blocks, word_size))(inp);
  #rs = Reshape((active_count,4))(inp);
  rs = Reshape((2,active_count*4*pairs))(inp)
  num_filters = active_count*4*pairs

  print(rs.shape)
  perm = Permute((2,1))(rs);
  print(perm.shape)
  #add a single residual layer that will expand the data to num_filters channels
  #this is a bit-sliced layer
  print("num_filters: ",num_filters)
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

def train_distinguisher(num_epochs,diff = (0,0,0,0x0001), num_rounds=7, depth=1,mode=1,trunc=(1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1),pairs = 1):
    inactive_count = 0;
    for i in trunc:
      if i == 0:
        inactive_count += 1
    
    #create the network
    net = make_resnet(depth=depth, reg_param=10**-5,active_count=16-inactive_count,pairs=pairs)
    net.compile(optimizer='adam',loss='mse',metrics=['acc']);
    
    # Draw the labels ONCE, so that all pairs in a sample share the same label.
    # (Before this fix, each pass of the loop below drew fresh labels and only
    # the last pass's labels were kept, so only the last pair matched its label.)
    n_train, n_eval = N_TRAIN, N_EVAL
    Y = np.frombuffer(urandom(n_train), dtype=np.uint8) & 1
    Y_eval = np.frombuffer(urandom(n_eval), dtype=np.uint8) & 1

    for i in range(pairs):
        if mode == 1:
            #baseline(fake) training data
            X, _ = cipher.make_train_data(n_train,num_rounds,diff,1,Y=Y);
            X_eval, _ = cipher.make_train_data(n_eval, num_rounds,diff,1,Y=Y_eval);
        
        elif mode == 2 or mode == 3:
            #generate training and validation data
            X, _ = cipher.real_differences_data(n_train,num_rounds,diff,1,mode,Y=Y);
            X_eval, _ = cipher.real_differences_data(n_eval, num_rounds,diff,1,mode,Y=Y_eval);
        
        # Truncated X
        for index, value in enumerate(reversed(trunc)) :
          # removing the inactive nibbles, leaving only active nibbles
          if value == 0:
            X = np.delete(X,slice((15-index)*4+64,(15-index)*4+4+64),1)
        for index, value in enumerate(reversed(trunc)) :
          # removing the inactive nibbles, leaving only active nibbles
          if value == 0:
            X = np.delete(X,slice((15-index)*4,(15-index)*4+4),1)
    
        # Truncated X_eval
        for index, value in enumerate(reversed(trunc)) :
          # removing the inactive nibbles, leaving only active nibbles
          if value == 0:
            X_eval = np.delete(X_eval,slice((15-index)*4+64,(15-index)*4+4+64),1)
        for index, value in enumerate(reversed(trunc)) :
          # removing the inactive nibbles, leaving only active nibbles
          if value == 0:
            X_eval = np.delete(X_eval,slice((15-index)*4,(15-index)*4+4),1)
            
        if i == 0:
            X_joined = X
            X_eval_joined = X_eval
        else:
            X_joined = np.concatenate((X_joined,X),axis=1)
            X_eval_joined = np.concatenate((X_eval_joined,X_eval),axis=1)
    
    # Arrange the input as [C_1..C_m | C'_1..C'_m], so that after the network's
    # Reshape((2, ...)) and Permute, each pair's C and C' line up as the two
    # channels (as in the single-pair PND). Has no effect when pairs == 1.
    X_joined = reorganize(X_joined,active=16-inactive_count,pairs=pairs)
    X_eval_joined = reorganize(X_eval_joined,active=16-inactive_count,pairs=pairs)
    
    
    #set up model checkpoint
    check = make_checkpoint(wdir+'best'+str(num_rounds)+'depth'+str(depth)+'.h5');
    #create learnrate schedule
    lr = LearningRateScheduler(cyclic_lr(10,0.002, 0.0001));
    
    earlystopping = callbacks.EarlyStopping(monitor ="val_loss",  mode ="min", patience = 5, restore_best_weights = True);
                                        
    #train and evaluate
    h = net.fit(X_joined,Y,epochs=num_epochs,batch_size=bs,validation_data=(X_eval_joined, Y_eval), callbacks=[lr,check]);
    np.save(wdir+'h'+str(num_rounds)+'r_depth'+str(depth)+'.npy', h.history['val_acc']);
    np.save(wdir+'h'+str(num_rounds)+'r_depth'+str(depth)+'.npy', h.history['val_loss']);
    dump(h.history,open(wdir+'hist'+str(num_rounds)+'r_depth'+str(depth)+'.p','wb'));
    print("Best validation accuracy: ", np.max(h.history['val_acc']));
    return(net, h,X_joined, Y, X_eval_joined, Y_eval);
