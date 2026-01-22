
########## import all packages ########

import warnings,sys,os
if not sys.warnoptions:
    warnings.simplefilter("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore" # Also affect subprocesses
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import logging
logging.getLogger('tensorflow').disabled = True
import warnings, glob
warnings.filterwarnings("ignore")
import pandas as pd,numpy as np
import tensorflow as tf,numpy as np,cv2
from tensorflow.keras.layers import Input,Reshape, Conv1D,Conv2D,GlobalMaxPool2D,Lambda,Attention,Flatten, GlobalAveragePooling1D,Concatenate, UpSampling2D,Bidirectional,LSTM,Dropout,Dense
from tensorflow.keras.models import load_model,Sequential,Model
from tensorflow.keras.layers import Layer
import tensorflow.keras.backend as K
from sklearn.model_selection import train_test_split
rn=0
from tensorflow.keras.layers import Convolution2D,Conv2D,MaxPooling2D,Conv2D, MaxPool2D, GlobalAveragePooling2D, Dropout
from tensorflow.keras.layers import Activation, Reshape,Flatten,Concatenate, Add, Input, Dense, Layer,SimpleRNN
from tensorflow.keras.models import Model
from tensorflow.keras import layers, models
from other.root import *
from other.Confusion_matrix import *


def load_data():
    xx=np.load('saved data/reducer_merged_p.npy')
    yy=np.load('saved data/reducer_merged_lab.npy')
    return xx,yy


one = (1, 1)
two = (2, 2)
three = (3, 3)
five = (5, 5)
seven = (7, 7)
thirteen = (13, 13)


class FireModule(object):
    """
    Fire Module computed as per the SqueezeNet paper
    """

    def __init__(self, layer_number: int, activation: str, kernel_initializer: str) -> None:
        """
        Constructor

        Arguments:
          layer_number       : Index of the Fire Module
          activation         : Activation to be used
          kernel_initializer : Kernel Weight Initialization technique

        Returns:
          None
        """

        self.layer_number = layer_number
        self.activation = activation
        self.kernel_initializer = kernel_initializer

    def build_module(self, fire_input: Layer) -> Layer:
        """
        Build the SqueezeNet

        Arguments:
          fire_input       : Input to Fire Module

        Returns:
          model            : SqueezeNet
        """

        global one, three, five

        output_size = 128 * (1 + (self.layer_number // 2))

        squeeze_1x1_filters = 16 * (1 + (self.layer_number // 2))
        expand_1x1_filters = expand_3x3_filters = output_size // 2

        squeeze_1x1 = Conv2D(name=f'fire_{self.layer_number + 2}_squeeze_1x1',
                             filters=squeeze_1x1_filters, kernel_size=one, strides=1, padding='valid',
                             activation=self.activation,
                             kernel_initializer=self.kernel_initializer)(fire_input)
        expand_1x1 = Conv2D(name=f'fire_{self.layer_number + 2}_expand_1x1',
                            filters=expand_1x1_filters, kernel_size=one, strides=1, padding='valid',
                            activation=self.activation,
                            kernel_initializer=self.kernel_initializer)(squeeze_1x1)
        expand_3x3 = Conv2D(name=f'fire_{self.layer_number + 2}_expand_3x3',
                            filters=expand_3x3_filters, kernel_size=three, strides=1, padding='same',
                            activation=self.activation,
                            kernel_initializer=self.kernel_initializer)(squeeze_1x1)

        fire = Concatenate(name=f'fire_{self.layer_number + 2}')([expand_1x1, expand_3x3])

        return fire

class SqueezeNet(object):
    """
    SqueezeNet Architecture
    """

    def __init__(self, activation: str = 'relu', kernel_initializer: str = 'glorot_uniform') -> None:
        """
        Constructor

        Arguments:
          activation         : Activation to be used
          kernel_initializer : Kernel Weight Initialization technique

        Returns:
          None
        """

        self.activation = activation
        self.kernel_initializer = kernel_initializer

    def vanilla_model(self, input_shape: tuple = (32, 32, 3), n_classes: int = 2) -> None:
        """
        Vanilla Implementation of SqueezeNet

        Arguments:
          input_shape         : Input Shape of the images
          n_classes           : Number of output classes

        Returns:
          None
        """
        from tensorflow.keras.layers import Input
        inp = Input(shape=input_shape, name='Input')

        # Conv1 Layer
        conv_1 = Conv2D(name="Conv_1",
                        filters=96, kernel_size=seven, strides=2, padding='same', activation=self.activation,
                        kernel_initializer=self.kernel_initializer)(inp)
        maxpool_1 = MaxPool2D(name="MaxPool_1",
                              pool_size=three, strides=2)(conv_1)

        # Fire 2-4
        fire_2 = FireModule(layer_number=0, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_1)
        fire_3 = FireModule(layer_number=1, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_2)
        fire_4 = FireModule(layer_number=2, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_3)

        # Max Pool after Fire4 Module
        maxpool_2 = MaxPool2D(name="MaxPool_2",
                              pool_size=three, strides=2)(fire_4)

        # Fire 5-8
        fire_5 = FireModule(layer_number=3, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_2)
        fire_6 = FireModule(layer_number=4, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_5)
        fire_7 = FireModule(layer_number=5, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_6)
        fire_8 = FireModule(layer_number=6, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_7)

        # Max Pool after Fire8 Module
        maxpool_3 = MaxPool2D(name="MaxPool_3",
                              pool_size=three, strides=2)(fire_8)

        fire_9 = FireModule(layer_number=7, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_3)

        # Dropout
        dropout = Dropout(0.5, name="Dropout")(fire_9)

        # Conv10 layer
        conv_10 = Conv2D(name="Conv_10",
                         filters=1000, kernel_size=one, strides=1, padding='valid', activation=self.activation,
                         kernel_initializer=self.kernel_initializer)(dropout)
        gap_11 = GlobalAveragePooling2D()(conv_10)

        # Add Dense(n_classes) and ouput == Dense layer
        out = Dense(n_classes, activation='softmax')(gap_11)

        self.model = Model(inputs=inp, outputs=out)

    def bypass_model(self, input_shape: tuple = (32, 32, 3), n_classes: int = 2) -> None:
        """
        Residual Inspired Bypass Implementation of SqueezeNet

        Arguments:
          input_shape         : Input Shape of the images
          n_classes           : Number of output classes

        Returns:
          None
        """

        inp = Input(shape=input_shape, name='Input')

        # Conv1 Layer
        conv_1 = Conv2D(name="Conv_1",
                        filters=96, kernel_size=seven, strides=2, padding='same', activation=self.activation,
                        kernel_initializer=self.kernel_initializer)(inp)
        maxpool_1 = MaxPool2D(name="MaxPool_1",
                              pool_size=three, strides=2)(conv_1)

        # Fire 2-4
        fire_2 = FireModule(layer_number=0, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_1)
        fire_3 = FireModule(layer_number=1, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_2)
        bypass_1 = Add(name="Bypass_1")([fire_2, fire_3])
        fire_4 = FireModule(layer_number=2, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(bypass_1)

        # Max Pool after Fire4 Module
        maxpool_2 = MaxPool2D(name="MaxPool_2",
                              pool_size=three, strides=2)(fire_4)

        # Fire 5-8
        fire_5 = FireModule(layer_number=3, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_2)
        bypass_2 = Add(name="Bypass_2")([maxpool_2, fire_5])
        fire_6 = FireModule(layer_number=4, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(bypass_2)
        fire_7 = FireModule(layer_number=5, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_6)
        bypass_3 = Add(name="Bypass_3")([fire_6, fire_7])
        fire_8 = FireModule(layer_number=6, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(bypass_3)

        # Max Pool after Fire8 Module
        maxpool_3 = MaxPool2D(name="MaxPool_3",
                              pool_size=three, strides=2)(fire_8)

        fire_9 = FireModule(layer_number=7, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_3)
        bypass_4 = Add(name="Bypass_4")([maxpool_3, fire_9])

        # Dropout
        dropout = Dropout(0.5, name="Dropout")(bypass_4)

        # Conv10 layer
        conv_10 = Conv2D(name="Conv_10",
                         filters=1000, kernel_size=one, strides=1, padding='valid', activation=self.activation,
                         kernel_initializer=self.kernel_initializer)(dropout)
        gap_11 = GlobalAveragePooling2D()(conv_10)

        out = Dense(4, activation='softmax')(gap_11)

        self.model = Model(inputs=inp, outputs=out)

    def build_model(self, input_shape: tuple = (32, 32, 3), n_classes: int = 4, choice: str = 'vanilla') -> Model:
        """
        Build SqueezeNet

        Arguments:
          input_shape         : Input Shape of the images
          n_classes           : Number of output classes
          choice              : Type of architecture (vanilla/bypass)
        Returns:
          model               : SqueezeNet Model
        """

        if choice == "vanilla":
            self.vanilla_model(input_shape, n_classes)
        else:
            self.bypass_model(input_shape, n_classes)

        return self.model

def csqueezenet_(X_train, Y_train, X_test, Y_test, db):
    tr_data, tr_lab, tst_data, tst_lab = X_train, Y_train, X_test, Y_test
    target = np.concatenate((tr_lab, tst_lab), axis=0)
    ln = len(set(Y_train.flatten()))
    xx = 500
    snet = SqueezeNet()
    model = snet.build_model(n_classes=ln, choice='vanilla')
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # model.summary()
    tr_lab_init = tr_lab
    tr_lab = tf.keras.utils.to_categorical(tr_lab)
    tr_data = np.resize(tr_data, (xx, 32, 32, 3))
    tr_lab = np.resize(tr_lab, (xx, ln))
    from tensorflow.keras.models import load_model
    if rn == 1: model.fit(tr_data, tr_lab, batch_size=64, epochs=ep,verbose=0)  # model.save('saved model/squeezenet_model.h5')
    # model = load_model('saved model/squeezenet_model.h5')
    # plot_model(model, to_file='model_squeezenet.jpg', show_shapes=True, dpi=800)
    tst_data = np.resize(tst_data, (X_test.shape[0], 32, 32, 3))
    y_pred = model.predict(tst_data)
    y_pred = y_pred.argmax(axis=-1)
    # y_pred = np.resize(y_pred, (tr_lab_init.shape))
    y_pred = array(y_pred, axis=[2, db])
    out, cm = multi_confu_matrix(Y_test, y_pred, l, m)
    return out, y_pred, cm[0], cm[1]


def rnn_(X_train, Y_train, X_test, Y_test, db):
    train_X = X_train.reshape(-1, 1, X_train.shape[1])
    test_X = X_test.reshape(-1, 1, X_test.shape[1])
    train_X = train_X.astype('float32')
    test_X = test_X.astype('float32')
    train_X = train_X / train_X.max()
    test_X = test_X / train_X.max()
    train_Y = tf.keras.utils.to_categorical(Y_train)
    test_Y = tf.keras.utils.to_categorical(Y_test)
    # Change the labels from categorical to one-hot encoding
    ln = len(set(Y_train.flatten()))
    Lab = np.concatenate((Y_train, Y_test))
    model = Sequential()
    model.add(SimpleRNN(22, return_sequences=True, input_shape=train_X[0].shape, activation='relu'))
    model.add(SimpleRNN(44, return_sequences=True, activation='relu'))
    model.add(SimpleRNN(88, activation='relu'))
    model.add(Dense(ln, activation='sigmoid'))
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop', metrics=['accuracy'])
    print('\n RNN')
    model.summary()
    rnn_train = model.fit(train_X, train_Y, batch_size=128, epochs=ep, verbose=0)
    pred = model.predict(test_X)
    y_pred = array(np.argmax(pred, axis=1), axis=[4, db])
    out, cm = multi_confu_matrix(Y_test, y_pred, l, m)
    return out, y_pred, cm[0], cm[1]


def lstm_(X_train, Y_train, X_test, Y_test,db):
        ln = len(set(Y_train.flatten()))
        # fix random seed for reproducibility
        np.random.seed(7)
        # load the dataset but only keep the top n words, zero the rest
        top_words = 5000
        train_X = X_train.reshape(-1, X_train.shape[1], 1)
        test_X = X_test.reshape(-1, X_train.shape[1], 1)
        train_X = train_X.astype('float32')
        test_X = test_X.astype('float32')
        train_X = train_X / train_X.max()
        test_X = test_X / train_X.max()
        Lab = np.concatenate((Y_train, Y_test))
        # Change the labels from categorical to one-hot encoding
        train_Y = tf.keras.utils.to_categorical(Y_train)
        test_Y = tf.keras.utils.to_categorical(Y_test)
        embedding_vecor_length = 32

        # Final evaluation of the model
        model = Sequential()
        model.add(LSTM(128, input_shape=(train_X.shape[1], train_X.shape[2])))
        model.add(Dropout(0.2))
        # number of features on the output
        model.add(Dense(ln, activation='sigmoid'))
        model.compile(loss='categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])
        model.summary()
        rnn_train = model.fit(train_X, train_Y, batch_size=128, epochs=ep, verbose=0)
        y_predict = array(np.argmax(model.predict(test_X), axis=1), axis=[3, db])
        out, cm = multi_confu_matrix(Y_test, y_predict)
        return out, y_predict, cm[0], cm[1]


def bilstm_(X_train, y_train,X_test, y_test,db):
    import numpy
    from keras.models import Sequential
    from keras.layers import Dense
    from keras.layers import LSTM
    from keras.layers import Dropout
    # fix random seed for reproducibility
    numpy.random.seed(7)
    # load the dataset but only keep the top n words, zero the rest
    top_words = 5000
    train_X = X_train.reshape(-1, X_train.shape[1], 1)
    test_X = X_test.reshape(-1, X_train.shape[1], 1)
    train_X = train_X.astype('float32')
    test_X = test_X.astype('float32')
    train_X = train_X / train_X.max()
    test_X = test_X / train_X.max()
    # Change the labels from categorical to one-hot encoding
    train_Y = tf.keras.utils.to_categorical(y_train)
    test_Y = tf.keras.utils.to_categorical(y_test)
    n_outputs =  train_Y.shape[1]
    # Final evaluation of the model
    model = Sequential()
    model.add(Bidirectional(LSTM(128,activation='relu', return_sequences=True), input_shape=(train_X.shape[1], train_X.shape[2])))
    model.add(Dropout(0.5))
    model.add(Bidirectional(LSTM(128)))
    model.add(Dropout(0.2))
    # number of features on the output
    model.add(Dense(n_outputs, activation='sigmoid'))
    model.compile(loss='categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])
    model.summary()
    bilstm_train = model.fit(train_X, train_Y, batch_size=128, epochs=10, verbose=0)
    pred = model.predict(test_X)
    y_pred = array(np.argmax(pred, axis=1), axis=[0, db])
    out, cm = multi_confu_matrix(y_test, y_pred, l, m)
    return out, y_pred, cm[0], cm[1]

Input, compression = 1, 0.1
def dense_net(X_train , y_train,X_test, y_test,db):
        # t = TicToc()
        # t.tic()
        Input ,compression= 1,0.1
        n = [0, 1]
        X_train = np.resize(X_train, (X_train.shape[0], 32, 32, 3))
        X_test = np.resize(X_test, (X_test.shape[0], 32, 32, 3))
        image_height, image_width, channel_size = X_train.shape[1], X_train.shape[2], X_train.shape[3]
        num_classes = len(np.unique(y_train))
        y_train = tf.keras.utils.to_categorical(y_train, num_classes)

        def denseblock(input, num_filter=12, dropout_rate=0.2):
            global compression
            temp = input
            for _ in range(l):
                BatchNorm = layers.BatchNormalization()(temp)
                relu = layers.Activation('relu')(BatchNorm)

                Conv2D_3_3 = layers.Conv2D(int(num_filter * compression), (3, 3), use_bias=False, padding='same')(relu)
                if dropout_rate > 0:
                    Conv2D_3_3 = layers.Dropout(dropout_rate)(Conv2D_3_3)
                concat = layers.Concatenate(axis=-1)([temp, Conv2D_3_3])
                temp = concat
            return temp

        ## transition Blosck
        def transition(input, num_filter=12, dropout_rate=0.2):
            global compression
            BatchNorm = layers.BatchNormalization()(input)
            relu = layers.Activation('relu')(BatchNorm)
            Conv2D_BottleNeck = layers.Conv2D(int(num_filter * compression), (1, 1), use_bias=False, padding='same')(
                relu)
            if dropout_rate > 0:
                Conv2D_BottleNeck = layers.Dropout(dropout_rate)(Conv2D_BottleNeck)
            avg = layers.AveragePooling2D(pool_size=(2, 2))(Conv2D_BottleNeck)
            return avg

        def concatenate(inputs, axis=-1, shape=None, **kwargs):
            """Functional interface to the `Concatenate` layer.

          >>> x = np.arange(20).reshape(2, 2, 5)
          >>> print(x)
          [[[ 0  1  2  3  4]
            [ 5  6  7  8  9]]
           [[10 11 12 13 14]
            [15 16 17 18 19]]]
          >>> y = np.arange(20, 30).reshape(2, 1, 5)
          >>> print(y)
          [[[20 21 22 23 24]]
           [[25 26 27 28 29]]]
          >>> tf.keras.layers.concatenate([x, y],
          ...                             axis=1)
          <tf.Tensor: shape=(2, 3, 5), dtype=int64, numpy=
          array([[[ 0,  1,  2,  3,  4],
                [ 5,  6,  7,  8,  9],
                [20, 21, 22, 23, 24]],
               [[10, 11, 12, 13, 14],
                [15, 16, 17, 18, 19],
                [25, 26, 27, 28, 29]]])>

          Args:
              inputs: A list of input tensors (at least 2).
              axis: Concatenation axis.
              **kwargs: Standard layer keyword arguments.

          Returns:
              A tensor, the concatenation of the inputs alongside axis `axis`.
          """
            return Concatenate(axis=axis, **kwargs)(inputs), shape

        # output layer
        def output_layer(input):
            # updation
            global compression
            BatchNorm = layers.BatchNormalization()(input)
            relu = layers.Activation('relu')(BatchNorm)
            global_average_pooling = GlobalAveragePooling2D()(relu)  # global average pooling
            global_max_pooling = GlobalMaxPool2D()(relu)  # global max pooling
            concat_lay = concatenate([global_average_pooling, global_max_pooling], shape=relu)[Input]
            AvgPooling = layers.AveragePooling2D(pool_size=(2, 2))(concat_lay)
            flat = layers.Flatten()(AvgPooling)
            output = layers.Dense(num_classes, activation='softmax')(flat)
            return output

        l = 7
        input = layers.Input(shape=(image_height, image_width, channel_size,))
        First_Conv2D = layers.Conv2D(30, (3, 3), use_bias=False, padding='same')(input)

        First_Block = denseblock(First_Conv2D, 30, 0.5)
        First_Transition = transition(First_Block, 30, 0.5)
        Last_Block = denseblock(First_Transition, 30, 0.5)
        output = output_layer(Last_Block)

        model = Model(inputs=[input], outputs=[output])

        # determine Loss function and Optimizer
        model.compile(loss='categorical_crossentropy', optimizer='Adam', metrics=['accuracy'])

        from keras.preprocessing.image import ImageDataGenerator
        datagen = ImageDataGenerator(height_shift_range=0.1, width_shift_range=0.1, shear_range=0.2, zoom_range=0.2,
                                     horizontal_flip=True)
        datagen.fit(X_train)
        data = datagen.flow(x=X_train, y=y_train, batch_size=50)
        step_size = X_train.shape[0] // 10
        y_predict = array(np.argmax(model.predict(X_test), axis=-1), axis=[3, db])
        out, cm = multi_confu_matrix(y_test, y_predict, ll, mm)
        return out, y_predict, cm[0], cm[1]


def reshape_(data):
    # Convert the data to the appropriate data type (e.g., uint8)
    data_uint8 = (data * 255).astype(np.uint8)
    # Reshape and resize the data
    resized_data = np.zeros((len(data), 32, 32, 1), dtype=np.uint8)
    for i in range(len(data_uint8)):
        img = data_uint8[i].reshape(1, data_uint8.shape[1])  # Reshape each feature for processing
        img_resized = cv2.resize(img, (32, 32))  # Resize the feature to the desired shape
        img_resized_3d = np.repeat(img_resized[:, :, np.newaxis], 1, axis=2)  # Convert to 3 channels
        resized_data[i] = img_resized_3d  # Assign the resized image to the corresponding index in the new array
    return resized_data


def LeNet_(x_train, y_train, x_test, Y_test, db):
    print("\n LeNet Model")
    ln = len(set(y_train.flatten()))
    x_train = reshape_(x_train)
    x_test = reshape_(x_test)
    input_shape_ = (32, 32, 1)
    y_train = tf.keras.utils.to_categorical(y_train)
    # Build the LeNet-5 model
    model = models.Sequential()
    # define the first set of CONV => ACTIVATION => POOL layers

    model.add(layers.Conv2D(16, (5, 5), activation='relu', input_shape=input_shape_))
    model.add(layers.MaxPooling2D((2, 2)))
    # define the second set of CONV => ACTIVATION => POOL layers
    model.add(layers.Conv2D(32, (5, 5), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    # define the first FC => ACTIVATION layers
    model.add(layers.Flatten())
    model.add(layers.Dense(120, activation='relu'))
    model.add(layers.Dense(84, activation='relu'))
    # define the second FC layer
    model.add(layers.Dense(ln, activation='softmax'))

    # Compile the model
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    # Train the model
    model.fit(x_train, y_train, epochs=ep, batch_size=64, validation_split=0.2, verbose=0)
    # ypred = model.predict(x_test)
    y_predict = array(np.argmax(model.predict(x_test), axis=1), axis=[0, db])
    out, cm = multi_confu_matrix(Y_test, y_predict, l, m)
    return out, y_predict, cm[0], cm[1]


def reshape_(data):
        # Convert the data to the appropriate data type (e.g., uint8)
        data_uint8 = (data * 255).astype(np.uint8)
        # Reshape and resize the data
        resized_data = np.zeros((len(data), 32, 32, 1), dtype=np.uint8)
        for i in range(len(data_uint8)):
            img = data_uint8[i].reshape(1, data_uint8.shape[1])  # Reshape each feature for processing
            img_resized = cv2.resize(img, (32, 32))  # Resize the feature to the desired shape
            img_resized_3d = np.repeat(img_resized[:, :, np.newaxis], 1, axis=2)  # Convert to 3 channels
            resized_data[i] = img_resized_3d  # Assign the resized image to the corresponding index in the new array
        return resized_data


def full_analysis_student_perf_prediction(db):

    def read_bigdata(db):
        ########## read dataset ###########

        df = pd.read_csv('Database//archive3//student_performance_prediction.csv')
        print(df.shape)

        df['Participation in Extracurricular Activities']=pd.factorize(df['Participation in Extracurricular Activities'])[0]

        df['Parent Education Level']=pd.factorize(df['Parent Education Level'])[0]
        # df['Passed']=pd.factorize(df['Passed'])[0]
        df = df.fillna('0')
        passed = df.loc[df['Passed'] == 'Yes'].index.values
        failed =df.loc[df['Passed'] == 'No'].index.values
        df1=df.loc[passed] # 19011
        df2 =df.loc[failed] # 18989
        dff= pd.concat([df1,df2])

        dff['Passed'] = pd.factorize(dff['Passed'])[0]
        data=dff.values[:,1:]
        data=data.astype('float')
        target=data[:,-1]
        return data, target

    data ,target= read_bigdata(db)
    # <<<<<<<<<<<<<< STEP1: Pre Processing  >>>>>>>>>>>>>>#

    # max absolute scaler#
    data = data/np.max(data)

    # augment#

    def data_Augmentation(data, lab):
        ln = len(set(lab))
        aug_data, aug_lab = [], []
        cnt = [sum(lab == i) for i in range(ln)]
        for i in range(ln):
            a = max(cnt)
            ag_data = np.zeros([2 * a + (a - cnt[i]), data.shape[1]])  # 2*a+(a-cnt[i]) to balance the label
            ag_lab = np.zeros([2 * a + (a - cnt[i])])
            Datas = data[np.where(lab == i)]
            Label = lab[np.where(lab == i)]
            for j in range(Datas.shape[1]):
                lb = np.min(Datas[:, j])
                ub = np.max(Datas[:, j])
                ag_data[:, j] = np.random.uniform(lb, ub, ag_data.shape[0])
            ag_lab[:] = i
            aug_data.extend(np.concatenate((Datas, ag_data), axis=0))
            aug_lab.extend(np.concatenate((Label, ag_lab), axis=0))
        augment_data, augment_lab = np.array(aug_data), np.array(aug_lab).astype('int')
        return augment_data, augment_lab

    aug_data,aug_lab = data_Augmentation(data,target)

    def mapper_reducer_phase():
        # <<<<<<<<<<<<<< STEP2: BIG DATA HANDLING >>>>>>>>>>>>>>#

        ###MAPPER: partitioned the data ###(D1,D2,D3...)

        preprocessed_data,Label = aug_data,aug_lab
        # reducer_mf = []
        reducer_f_fun_c = []
        reducer_f_fun_p = []
        reducer_tar = []
        ms = 5
        f = int((len(preprocessed_data) + (ms - (len(preprocessed_data) % ms))) / ms)
        l = int(f - (ms - (len(preprocessed_data) % ms)))

        for i in range(ms):  ##  loop runs upto mapper size
            # splitting data
            if i < ms - 1:
                data,tar = [],[]
                a = i * f
                for j in range(a, f + a):
                    data.append(preprocessed_data[j])  ### partitioned the data ###
                    tar.append(Label[j])
                ### file in mapper ###EDi
                print(' Data in Mapper processed >>> ')

                enc_data_p = []
                f_fun_h = []
                enc_data_c = []
                # for k in range(len(data)):
                temp_tar = []
                temp_h = []
                temp_en = []
                # for j in range(len(data[k])):
                    ### mapper phase###
                F=np.array(data)
                input_data =F

                class GlobalResponseNormalization(Layer):
                    def __init__(self, **kwargs):
                        super(GlobalResponseNormalization, self).__init__(**kwargs)

                    def build(self, input_shape):
                        self.gamma = self.add_weight(name='gamma',
                                                     shape=(input_shape[-1],),  # One gamma per channel
                                                     initializer=tf.keras.initializers.Ones(),  # Initialize with ones
                                                     trainable=True)
                        self.beta = self.add_weight(name='beta',
                                                    shape=(input_shape[-1],),  # One beta per channel
                                                    initializer=tf.keras.initializers.Zeros(),  # Initialize with zeros
                                                    trainable=True)
                        super(GlobalResponseNormalization, self).build(input_shape)

                    def call(self, x):
                        # Calculate L2 norm across feature channels (axis=-1)
                        norm = K.sqrt(K.sum(K.square(x), axis=-1, keepdims=True))

                        # Normalize and apply gamma and beta
                        x_grn = self.gamma * x / (norm + K.epsilon()) + self.beta
                        return x_grn

                    def compute_output_shape(self, input_shape):
                        return input_shape

                class CrossAttention(Layer):
                    def __init__(self, units, **kwargs):
                        super().__init__(**kwargs)
                        self.units = units

                    def build(self, input_shape):
                        self.Wq = self.add_weight(shape=(input_shape[0][-1], self.units), initializer="glorot_uniform",
                                                  trainable=True, name="Wq")
                        self.Wk = self.add_weight(shape=(input_shape[1][-1], self.units), initializer="glorot_uniform",
                                                  trainable=True, name="Wk")
                        self.Wv = self.add_weight(shape=(input_shape[1][-1], self.units), initializer="glorot_uniform",
                                                  trainable=True, name="Wv")
                        super().build(input_shape)

                    def call(self, inputs):
                        query, key, value = inputs
                        query = K.dot(query, self.Wq)
                        key = K.dot(key, self.Wk)
                        value = K.dot(value, self.Wv)
                        attention_scores = K.batch_dot(query, K.permute_dimensions(key, [0, 2, 1]))
                        attention_weights = K.softmax(attention_scores, axis=-1)
                        weighted_value = K.batch_dot(attention_weights, value)
                        return weighted_value

                def create_prop_LSTM_model(input_shape):
                    ln = len(set(aug_lab.flatten()))
                    inputs = Input(shape=input_shape)

                    # First convolutional block (Corrected)
                    x1 = Conv1D(filters=64, kernel_size=1, activation='relu', padding='same')(inputs)
                    x1 = LSTM(64, return_sequences=True)(x1)  # Keep sequences
                    x1 = Conv1D(filters=128, kernel_size=1, activation='relu', padding='same')(x1)
                    x1 = GlobalAveragePooling1D()(x1)  # Global average pooling to reduce to 2D

                    # Apply Global Response Normalization
                    # Second convolutional block
                    x2 = Conv1D(filters=64, kernel_size=1, activation='relu', padding='same')(inputs)
                    x2 = Conv1D(filters=128, kernel_size=1, activation='relu', padding='same')(x2)
                    x2 = GlobalAveragePooling1D()(x2)  # Global average pooling to reduce to 2D

                    # Concatenate
                    concatenated = Concatenate()([x1, x2])
                    concatenated = GlobalResponseNormalization()(concatenated)  # Add GRN layer here

                    ########
                    # Cross Attention Layer ( Change)
                    attention_out = CrossAttention(concatenated.shape[-1])(
                        [tf.expand_dims(x1, 1), tf.expand_dims(x2, 1), tf.expand_dims(x2, 1)])
                    attention_out = Flatten()(attention_out)
                    concatenated = Concatenate()([concatenated, attention_out])
                    ######

                    # ... rest of your model (LSTM layers, Dense layers, etc.)
                    concatenated = tf.expand_dims(concatenated, axis=-1)
                    concatenated = LSTM(64, return_sequences=True)(concatenated)
                    concatenated = LSTM(64, return_sequences=False)(concatenated)
                    fc1 = Dense(28, activation='relu')(concatenated)
                    fc2 = Dense(ln, activation='softmax')(fc1)

                    model = Model(inputs=inputs, outputs=fc2)
                    print(model.summary())
                    return model

                X_train, X_test, Y_train, Y_test = train_test_split(input_data, tar, train_size=0.7, random_state=0)

                # Create the model
                train_X = X_train.reshape(-1, X_train.shape[1], 1)
                test_X = input_data.reshape(-1, input_data.shape[1], 1)
                train_Y = tf.keras.utils.to_categorical(Y_train)
                test_Y = tf.keras.utils.to_categorical(tar)

                # Define input shape (e.g., 100 time steps with 10 features)
                input_shape = (train_X.shape[1], train_X.shape[2])
                model = create_prop_LSTM_model(input_shape)

                # Get the output of the LSTM layer
                intermediate_layer_model = Model(inputs=model.input, outputs=model.layers[-2].output)  # model.layers[1] is the lstm layer
                lstm_intermediatefeatures = intermediate_layer_model.predict(test_X)
                reducer_f_fun_p.append(lstm_intermediatefeatures)
                reducer_tar.append(tar)



     ########### REDUCER : Merge all the fused feature  ###########
        #  Merge the data into a single file #
        merge_reducer_p = []
        merge_reducer_tar=[]
        for mm in range(len(reducer_f_fun_p)):
            merge_reducer_p.extend(reducer_f_fun_p[mm])
            merge_reducer_tar.extend(reducer_tar[mm])

        reducer_merged_p = np.array(merge_reducer_p)
        reducer_merged_lab = np.array(merge_reducer_tar)

        if rn:
            np.save('saved data/reducer_merged_p',reducer_merged_p)
            np.save('saved data/reducer_merged_lab',reducer_merged_lab)


    if rn==1 : mapper_reducer_phase()

    fused_feat,fused_lab =load_data()

    # <<<<<<<<<<<<<< STEP3: Classification >>>>>>>>>>>>>>#

    def linknet_(x_train, y_train, x_test, y_test, db):

        def encoder_block(inputs, num_filters, name):
            x = layers.Conv2D(num_filters, (3, 3), padding='same', name=f'{name}_conv1')(inputs)
            x = layers.BatchNormalization(name=f'{name}_bn1')(x)
            x = layers.ReLU(name=f'{name}_relu1')(x)
            x = layers.Conv2D(num_filters, (3, 3), padding='same', name=f'{name}_conv2')(x)
            x = layers.BatchNormalization(name=f'{name}_bn2')(x)
            shortcut = x
            x = layers.ReLU(name=f'{name}_relu2')(x)
            x = layers.MaxPooling2D((2, 2))(x)
            return x

        def LinkNetClassification(num_classes, input_shape=(128, 128, 3)):
            inputs = tf.keras.Input(shape=input_shape)
            encoder1 = encoder_block(inputs, 32, 'enc1')
            encoder2 = encoder_block(encoder1, 64, 'enc2')
            encoder3 = encoder_block(encoder2, 128, 'enc3')
            encoder4 = encoder_block(encoder3, 256, 'enc4')

            # Global Average Pooling
            x = layers.GlobalAveragePooling2D()(encoder4)

            # Classification output layer
            outputs = layers.Dense(num_classes, activation='softmax')(x)

            return models.Model(inputs, outputs, name='linknet_classification')

        # print("linknet")
        x_train = reshape_(x_train)
        x_test = reshape_(x_test)
        # Instantiate the LinkNet-like classification model
        ln = len(set(y_train.flatten()))
        num_classes = ln  # Define the number of classes for your classification task
        input_shape = (32, 32, 1)
        model = LinkNetClassification(num_classes, input_shape)
        # Compile the model with appropriate loss and metrics
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        y_train = tf.keras.utils.to_categorical(y_train, num_classes)
        # Train the model
        model.fit(x_train, y_train, batch_size=64, epochs=ep, verbose=0)
        y_predict = model.predict(x_test)
        # y_predict = np.argmax(y_predict, axis=1)
        y_pred = array(np.argmax(y_predict, axis=1), axis=[0, db])
        out, cm = multi_confu_matrix(y_test, y_pred)
        return out, y_pred, cm[0], cm[1]

    def prop_lb(x_train, x_test, y_train, y_test, db):
        print('\nLinknet Model')
        y_predict1 = linknet_(x_train, y_train, x_test, y_test, db)
        return y_predict1[1]


    def Testing_process(feat, label, db):
        def comp(X_train, X_test, Y_train, Y_test, db):
            pred = [rnn_, LeNet_, lstm_, dense_net, csqueezenet_,bilstm_]
            pos = len(pred)
            lp = np.load('pre_evaluated/tp.npy')
            pred_out = []
            for i in range(0, pos):
                print('lp=' + str(lp) + '_method=' + str(i))
                out, y_pred, cm, ttn = pred[i](X_train, Y_train, X_test, Y_test, db)
                pred_out.append(y_pred)
            return pred_out

        def metrices_(pred, Y_test):
            out = multi_confu_matrix(Y_test, pred)
            return out

        def method(X_train, X_test, Y_train, Y_test):
            vv = []
            vv.extend(comp(X_train, X_test, Y_train, Y_test, db))
            vv.append(prop_lb(X_train, X_test, Y_train, Y_test, db))
            return vv

        learn_percent, learning_percentage = [0.6, 0.7, 0.8, 0.9], ['60', '70', '80', '90']
        for lp, lpstr in zip(learn_percent, learning_percentage):
            feat = feat / np.max(feat)
            X_train, X_test, Y_train, Y_test = train_test_split(feat, label, train_size=lp, random_state=0)
            np.save(f'pre_evaluated/Actual-' + str(lpstr) + str(db), Y_test)
            np.save('pre_evaluated/Y_test', Y_test)
            np.save('pre_evaluated/tp', lp)
            pred_va = np.array(method(X_train, X_test, Y_train, Y_test))
            np.save('pre_evaluated/Predicted-' + str(lpstr) + str(db), pred_va)
            out = np.array([metrices_(pre, Y_test) for idx, pre in enumerate(pred_va)])
            result_ = np.array([out[i][0] for i in range(len(out))])
            TPTN = np.array([out[i][1][0] for i in range(len(out))])
            CM = np.array([out[i][1][1] for i in range(len(out))])
            # rnn_, LeNet_, bilstm_, dense_net, csqueezenet_,bilstm_
            clmn = ['RNN', 'Lenet', 'Lstm', 'Densenet', 'SqueezeNet', 'Bilstm', 'PROPOSED']
            indx = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f_measure', 'mcc', 'npv', 'fpr', 'fnr']
            globals()['df' + lpstr] = pd.DataFrame(result_.transpose(), columns=clmn, index=indx)
            indx1 = ['TP', 'TN', 'FP', 'FN']
            globals()['df_' + lpstr] = pd.DataFrame(TPTN.transpose(), columns=clmn, index=indx1)
            if rn: np.save('pre_evaluated/cm-' + str(lpstr) + str(db), CM)
        key = ['60', '70', '80', '90']
        frames = [df_60, df_70, df_80, df_90]
        df1 = pd.concat(frames, keys=key, axis=0)
        if rn:df1.to_csv(f'pre_evaluated/TP_TN-' + str(db) + '.csv')
        key = ['60', '70', '80', '90']
        frames = [df60, df70, df80, df90]
        df1 = pd.concat(frames, keys=key, axis=0)
        if rn: df1.to_csv(f'pre_evaluated/Performance-' + str(db) + '.csv')

    Testing_process(fused_feat,fused_lab, db)





from other import popup
###### main execution ##############
db=1
vvv = popup.PopupYesNo('')
if vvv == "Full analysis + Plots":
    full_analysis_student_perf_prediction(db)
    plotresult(db)
    plt.show()
else:
    plotresult(db)
    plt.show()


# db=1
# full_analysis_student_perf_prediction(db)
# plotresult(db)
# plt.show()