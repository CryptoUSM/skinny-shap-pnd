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
from keras.layers import Dense, Conv1D, Conv2D, Input, Reshape, Permute, Add, Flatten, BatchNormalization, Activation
from keras import backend as K
from keras.regularizers import l2
from keras import callbacks

bs = 5000;
wdir = './freshly_trained_nets/'
SEED = 0

# Training / validation set sizes (see README for the value used for each table)
# 10**6 / 10**5 for Tables 5.8 and 5.9; set 10**7 / 10**6 for the final PND (Table 5.11).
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
    
# Input tensor shapes tested in Section 5.4.3, for m pairs and n active cells.
# Each entry is (base Reshape, Permute). Thesis names are for n = 3, m = 3.
#   (m,2,4n) family, Table 5.8: Reshape to (m, 2, 4n)
#   (m,2n,4) family, Table 5.9 and the final PND (Table 5.11): Reshape to (m, 2n, 4)
# Both families need the per-pair input order [C_1 C'_1 | C_2 C'_2 | ...].
SHAPES = {
    '(m,2,4n)': ('m,2,4n', (1, 2, 3)),   # Table 5.8 (3,2,12)
    '(2,4n,m)': ('m,2,4n', (2, 3, 1)),   # Table 5.8 (2,12,3)
    '(4n,m,2)': ('m,2,4n', (3, 1, 2)),   # Table 5.8 (12,3,2)
    '(m,2n,4)': ('m,2n,4', (1, 2, 3)),   # Table 5.9 (3,6,4)
    '(2n,4,m)': ('m,2n,4', (2, 3, 1)),   # Table 5.9 (6,4,3)
    '(4,m,2n)': ('m,2n,4', (3, 1, 2)),   # Table 5.9 (4,3,6); final PND (4,1,6); the original code's shape
    '(m,4,2n)': ('m,2n,4', (1, 3, 2)),   # Table 5.9 (3,4,6); final PND (1,4,6)
    '(4,2n,m)': ('m,2n,4', (3, 2, 1)),   # Table 5.9 (4,6,3)
    '(2n,m,4)': ('m,2n,4', (2, 1, 3)),   # Table 5.9 (6,3,4)
}

  #make residual tower of convolutional blocks
def make_resnet(num_blocks=1, num_filters=32, num_outputs=1, d1=64, d2=64, word_size=64, ks=3,depth=5, reg_param=0.0001, final_activation='sigmoid',active_count=16,pairs = 1, shape='(4,m,2n)'):
  print("No. Cells: ",active_count)
  #Input and preprocessing layers
  #inp = Input(shape=(num_blocks * word_size * 2,));
  inp = Input(shape=(active_count*4*2*pairs,))
  print(inp.shape)
  #rs = Reshape((2 * num_blocks, word_size))(inp);
  #rs = Reshape((active_count,4))(inp);
  base, perm_order = SHAPES[shape]
  if base == 'm,2,4n':
    rs = Reshape((pairs,2,active_count*4))(inp)
  else:
    rs = Reshape((pairs,active_count*2,4))(inp)
  num_filters = (active_count * 2*4) if (active_count * 2*4) > 32 else 32

  print(rs.shape)
  perm = Permute(perm_order)(rs);
  print(perm.shape)
  #add a single residual layer that will expand the data to num_filters channels
  #this is a bit-sliced layer
  print("num_filters: ",num_filters)
  conv0 = Conv2D(num_filters, kernel_size=1, padding='same', kernel_regularizer=l2(reg_param))(perm);
  conv0 = BatchNormalization()(conv0);
  conv0 = Activation('relu')(conv0);
  #add residual blocks
  shortcut = conv0;
  for i in range(depth):
    conv1 = Conv2D(num_filters, kernel_size=ks, padding='same', kernel_regularizer=l2(reg_param))(shortcut);
    conv1 = BatchNormalization()(conv1);
    conv1 = Activation('relu')(conv1);
    conv2 = Conv2D(num_filters, kernel_size=ks, padding='same',kernel_regularizer=l2(reg_param))(conv1);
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

def train_distinguisher(num_epochs,diff = (0,0,0,0x0001), num_rounds=7, depth=1,mode=1,trunc=(1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1),pairs = 1, shape='(4,m,2n)'):
    inactive_count = 0;
    for i in trunc:
      if i == 0:
        inactive_count += 1
    
    #create the network
    net = make_resnet(depth=depth, reg_param=10**-5,active_count=16-inactive_count,pairs=pairs,shape=shape)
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
    
    # Do NOT reorganize here: the 3D network's Reshape((pairs, active*2, 4)) expects
    # the per-pair order [C_1 C'_1 | C_2 C'_2 | ...], which is what the loop builds.
    #X_joined = reorganize(X_joined,active=16-inactive_count,pairs=pairs)
    #X_eval_joined = reorganize(X_eval_joined,active=16-inactive_count,pairs=pairs)
    
    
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
