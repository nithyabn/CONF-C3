import tensorflow as tf,numpy as np
from tensorflow.keras.layers import Input,Reshape, Conv1D,Conv2D,Lambda,Attention,Flatten, GlobalAveragePooling1D,Concatenate, UpSampling2D,Bidirectional,LSTM,Dropout,Dense
from tensorflow.keras.models import load_model,Sequential,Model
from tensorflow.keras.layers import Layer
import tensorflow.keras.backend as K



# def lstm_(X_train, Y_train, X_test, Y_test,db):
#     ln = len(set(Y_train.flatten()))
#     # fix random seed for reproducibility
#     np.random.seed(7)
#     # load the dataset but only keep the top n words, zero the rest
#     top_words = 5000
#     train_X = X_train.reshape(-1, X_train.shape[1], 1)
#     test_X = X_test.reshape(-1, X_train.shape[1], 1)
#     train_X = train_X.astype('float32')
#     test_X = test_X.astype('float32')
#     train_X = train_X / train_X.max()
#     test_X = test_X / train_X.max()
#     Lab = np.concatenate((Y_train, Y_test))
#     # Change the labels from categorical to one-hot encoding
#     train_Y = tf.keras.utils.to_categorical(Y_train)
#     test_Y = tf.keras.utils.to_categorical(Y_test)
#     embedding_vecor_length = 32
#
#     # Final evaluation of the model
#     model = Sequential()
#     model.add(LSTM(128, input_shape=(train_X.shape[1], train_X.shape[2])))
#     model.add(Dropout(0.2))
#     # number of features on the output
#     model.add(Dense(ln, activation='sigmoid'))
#     model.compile(loss='categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])
#     model.summary()
#     rnn_train = model.fit(train_X, train_Y, batch_size=128, epochs=1, verbose=0)
#     pred = model.predict(test_X)

'''def create_prop_LSTM_model(input_shape):
    # Input layer
    inputs = Input(shape=input_shape)

    # First convolutional block
    x1 = Conv1D(filters=64, kernel_size=1, activation='relu', padding='same')(inputs)
    x1 = LSTM(64, return_sequences=False)(x1)
    x1=tf.expand_dims(x1, axis=-1)
    x1 = Conv1D(filters=128, kernel_size=1, activation='relu', padding='same')(x1)

    # Second convolutional block
    x2 = Conv1D(filters=64, kernel_size=1, activation='relu', padding='same')(inputs)
    x2 = Conv1D(filters=128, kernel_size=1, activation='relu', padding='same')(x2)



    # Concatenate the outputs of the LSTM layers
    concatenated = Concatenate()([x1, x2])
    # Apply LSTM layers to each convolutional output
    concatenated = LSTM(64, return_sequences=False)(concatenated)
    concatenated = LSTM(64, return_sequences=False)(concatenated)

    # Fully connected layers
    fc1 = Dense(128, activation='relu')(concatenated)
    fc2 = Dense(ln, activation='softmax')(fc1)  # For binary classification

    # Create the model
    model = Model(inputs=inputs, outputs=fc2)

    return model
'''



class GlobalResponseNormalization(Layer):
    def __init__(self, **kwargs):
        super(GlobalResponseNormalization, self).__init__(**kwargs)

    def build(self, input_shape):
        self.gamma = self.add_weight(name='gamma',
                                      shape=(input_shape[-1],),  # One gamma per channel
                                      initializer=tf.keras.initializers.Ones(), # Initialize with ones
                                      trainable=True)
        self.beta = self.add_weight(name='beta',
                                     shape=(input_shape[-1],),  # One beta per channel
                                     initializer=tf.keras.initializers.Zeros(), # Initialize with zeros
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
        self.Wq = self.add_weight(shape=(input_shape[0][-1], self.units), initializer="glorot_uniform", trainable=True, name="Wq")
        self.Wk = self.add_weight(shape=(input_shape[1][-1], self.units), initializer="glorot_uniform", trainable=True, name="Wk")
        self.Wv = self.add_weight(shape=(input_shape[1][-1], self.units), initializer="glorot_uniform", trainable=True, name="Wv")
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
    inputs = Input(shape=input_shape)

    # First convolutional block (Corrected)
    x1 = Conv1D(filters=64, kernel_size=1, activation='relu', padding='same')(inputs)
    x1 = LSTM(64, return_sequences=True)(x1) # Keep sequences
    x1 = Conv1D(filters=128, kernel_size=1, activation='relu', padding='same')(x1)
    x1 = GlobalAveragePooling1D()(x1)  # Global average pooling to reduce to 2D

    # Apply Global Response Normalization


    # Second convolutional block
    x2 = Conv1D(filters=64, kernel_size=1, activation='relu', padding='same')(inputs)
    x2 = Conv1D(filters=128, kernel_size=1, activation='relu', padding='same')(x2)
    x2 = GlobalAveragePooling1D()(x2) # Global average pooling to reduce to 2D

    # Concatenate
    concatenated = Concatenate()([x1, x2])
    concatenated = GlobalResponseNormalization()(concatenated) # Add GRN layer here
    # # Attention Layer
    # attention_out = Attention()([tf.expand_dims(concatenated,1), tf.expand_dims(concatenated,1)]) # Apply attention to the concatenated output
    # concatenated = Flatten()(attention_out)


    ########
    # Cross Attention Layer (Crucial Change)
    attention_out = CrossAttention(concatenated.shape[-1])([tf.expand_dims(x1, 1), tf.expand_dims(x2, 1), tf.expand_dims(x2, 1)])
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
    return model
# Example: Generate synthetic data


x_train =np.random.uniform(0,1,size=(100,784))
x_test =np.random.uniform(0,1,size=(50,784))
y_train =np.random.randint(0,2,100)
y_test =np.random.randint(0,2,50)
ln=2



train_X = x_train.reshape(-1, x_train.shape[1], 1)
test_X = x_test.reshape(-1, x_train.shape[1], 1)
train_Y = tf.keras.utils.to_categorical(y_train)
test_Y = tf.keras.utils.to_categorical(y_test)
# Define input shape (e.g., 100 time steps with 10 features)
input_shape = (train_X.shape[1], train_X.shape[2])
ln =len(set(y_train.flatten()))
# Create the model
model = create_prop_LSTM_model(input_shape)

# Get the output of the LSTM layer
intermediate_layer_model = Model(inputs=model.input, outputs=model.layers[-2].output) #model.layers[1] is the lstm layer
lstm_features = intermediate_layer_model.predict(train_X)


# # y_predict1 = lstm_(x_train, y_train, x_test, y_test, ln)
# # Compile the model
# model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#
# # Train the model
# model.fit(train_X, train_Y, epochs=1, batch_size=32,verbose=0)
# pred = model.predict(test_X)

a=1

# import tensorflow as tf, numpy as np
# from tensorflow.keras import layers, models
#
#
# # Define CrossAttention layer for feature fusion
# class CrossAttention(layers.Layer):
#     def __init__(self, output_dim, num_heads=8):
#         super(CrossAttention, self).__init__()
#
#         # Multi-head attention layer from Keras
#         self.attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=output_dim)
#
#         # Dense layers to project features to the same dimension
#         self.query_proj = layers.Dense(output_dim)
#         self.key_proj = layers.Dense(output_dim)
#         self.value_proj = layers.Dense(output_dim)
#
#     def call(self, am_resnet_features, wav2vec_features):
#         """
#         am_resnet_features: Tensor of shape [batch_size, seq_len, feature_dim]
#         wav2vec_features: Tensor of shape [batch_size, seq_len, feature_dim]
#         """
#
#         # Project features to a common space for cross-attention
#         query = self.query_proj(am_resnet_features)  # Shape: [batch_size, seq_len, output_dim]
#         key = self.key_proj(wav2vec_features)  # Shape: [batch_size, seq_len, output_dim]
#         value = self.value_proj(wav2vec_features)  # Shape: [batch_size, seq_len, output_dim]
#
#         # Apply multi-head attention
#         attention_output, attention_weights = self.attention(query, key, value, return_attention_scores=True)
#
#         return attention_output, attention_weights
#
#
# # Define the emotion prediction model using cross-attention feature fusion
# class PredictionModel(tf.keras.Model):
#     def __init__(self, am_resnet_dim, wav2vec_dim, output_dim, hidden_dim, num_heads=8):
#         super(PredictionModel, self).__init__()
#
#         # Cross-attention layer
#         self.cross_attention = CrossAttention(output_dim, num_heads)
#
#         # Fully connected layers for emotion classification
#         self.fc1 = layers.Dense(hidden_dim, activation='relu')
#         self.fc2 = layers.Dense(output_dim, activation='softmax')  # Assuming a classification problem
#
#     def call(self, am_resnet_features, wav2vec_features):
#         # Apply cross-attention
#         attn_output, _ = self.cross_attention(am_resnet_features, wav2vec_features)
#
#         # Global average pooling over the sequence length
#         x = tf.reduce_mean(attn_output, axis=1)  # Shape: [batch_size, output_dim]
#
#         # Fully connected layers to classify emotion
#         x = self.fc1(x)
#         x = self.fc2(x)
#
#         return x
#
#
# cnn_feat=np.random.uniform(100,4)
# resnet_feat=np.random.uniform(100,4)
#
# for i in range(0, 3):
#                 cnn_fet = cnn_feat
#                 resnet_fet = resnet_feat
#                 batch_size = 32
#                 am_resnet_dim = 23564  # AM-ResNet feature dimension
#                 cnn_dim = 512  # Wav2Vec feature dimension
#                 output_dim = 2  # Number of emotion classes (binary classification)
#                 hidden_dim = 512  # Hidden layer dimension for classification
#                 # Create the model
#                 mode1 = PredictionModel(am_resnet_dim, cnn_dim, output_dim, hidden_dim)
#                 # Forward pass
#                 final_predictions = model(resnet_fet, cnn_fet)
#                 final_feat.extend(final_predictions)




############################
import numpy as np
import multiprocessing
import os
from multiprocessing import freeze_support # Import freeze_support

def mapper(row_index, row):
    """Simulates the mapper: emits key-value pairs for a row."""
    results = []
    for j in range(len(row)):
        key = j  # Column index as key
        value = (row[j], 1,row_index)  # (Value, Count, row_index) as value
        results.append((key, value))
    return results

def reducer(items):
    """Simulates the reducer: aggregates values for a key."""
    total_sum = sum(val * cnt for val, cnt,row_index in items)
    total_count = sum(cnt for _, cnt,row_index in items)
    row_indexes=list(set(row_index for _,_,row_index in items))
    average = total_sum / total_count if total_count > 0 else 0
    return average,row_indexes

def simulate_mapreduce(matrix):
    """Simulates the MapReduce process."""
    with multiprocessing.Pool(processes=os.cpu_count()) as pool:
        mapped_results = pool.starmap(mapper, [(i, row) for i, row in enumerate(matrix)]) #send row index to mapper

    # Flatten the list of lists
    flattened_mapped_results = [item for sublist in mapped_results for item in sublist]

    # Group by key (column index)
    grouped_results = {}
    for key, value in flattened_mapped_results:
        grouped_results.setdefault(key, []).append(value)

    # Reduce
    reduced_results = {key: reducer(values) for key, values in grouped_results.items()}
    return reduced_results

def create_example_matrix(rows, cols):
    """Creates a sample matrix for demonstration."""
    return np.random.rand(rows, cols)

def read_matrix_from_file(filename):
    """Reads matrix from file."""
    try:
        matrix = []
        with open(filename, 'r') as f:
            for line in f:
                try:
                    row = np.fromstring(line.strip(), sep=' ')
                    if len(row) > 0:  # Check if the row has at least one element
                        matrix.append(row)
                except ValueError:
                    print(f"Skipping invalid line: {line.strip()}")
        return np.array(matrix) if matrix else np.array([])  # Return empty array if file is empty
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        return np.array([])
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return np.array([])


if __name__ == '__main__': # This is the crucial part
    freeze_support() # Call freeze_support() if running on Windows
    # Example usage (creating a random matrix):
    rows = 1000
    cols = 4
    example_matrix = create_example_matrix(rows, cols)
    reduced_results = simulate_mapreduce(example_matrix)

    print("Results for random generated matrix:")
    for key, (average,row_indexes) in reduced_results.items():
        print(f"Column {key}: Average = {average} row indexes are {row_indexes}")

    # Example usage (reading from a file):
    filename = "matrix.txt"  # Replace with your file name
    matrix_from_file = read_matrix_from_file(filename)

    if matrix_from_file.size > 0:
        reduced_results_file = simulate_mapreduce(matrix_from_file)
        print("\nResults from file:")
        for key, (average,row_indexes) in reduced_results_file.items():
            print(f"Column {key}: Average = {average} row indexes are {row_indexes}")
    elif filename !="matrix.txt":
        print("No matrix loaded from file. Using generated matrix")
    else:
        print("No matrix loaded from file. Please create matrix.txt file")

a=1
# # Example usage (creating a random matrix):
# rows = 1000
# cols = 4
# example_matrix = create_example_matrix(rows, cols)
# reduced_results = simulate_mapreduce(example_matrix)
#
# print("Results for random generated matrix:")
# for key, (average,row_indexes) in reduced_results.items():
#     print(f"Column {key}: Average = {average} row indexes are {row_indexes}")
#
# # Example usage (reading from a file):
# filename = "matrix.txt"  # Replace with your file name
# matrix_from_file = read_matrix_from_file(filename)
#
# if matrix_from_file.size > 0:
#     reduced_results_file = simulate_mapreduce(matrix_from_file)
#     print("\nResults from file:")
#     for key, (average,row_indexes) in reduced_results_file.items():
#         print(f"Column {key}: Average = {average} row indexes are {row_indexes}")
# elif filename !="matrix.txt":
#     print("No matrix loaded from file. Using generated matrix")
# else:
#     print("No matrix loaded from file. Please create matrix.txt file")