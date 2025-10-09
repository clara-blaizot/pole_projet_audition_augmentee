from imports import *

# Default version of the CNN-DNN model (before Optuna tuning)
# Combines anthropometric and photo features for a single ear (left or right)
# Outputs a 200-dimensional HRTF vector
# def CNN_DNN_1ear():
#     main_input = tf.keras.layers.Input(shape=(19,), name='main_input')
#     x = tf.keras.layers.Dense(32, activation='relu')(main_input)
#     x = tf.keras.layers.Dense(32, activation='relu')(x) 
#     x = tf.keras.layers.Dense(32, activation='relu')(x)
#     anthro_out = tf.keras.layers.Dense(8, activation='linear')(x)

#     photo_input = tf.keras.layers.Input(shape=(32,32,1), name='photo_input')
#     y = tf.keras.layers.Conv2D(16, (3, 3), activation='relu')(photo_input)
#     y = tf.keras.layers.MaxPooling2D((2, 2))(y)
#     y = tf.keras.layers.Conv2D(16, (3, 3), activation='relu')(y)
#     y = tf.keras.layers.MaxPooling2D((2, 2))(y)
#     y = tf.keras.layers.Flatten()(y)
#     photo_output = tf.keras.layers.Dense(8, activation='relu')(y)

#     z = tf.keras.layers.concatenate([anthro_out, photo_output])
#     z = tf.keras.layers.Dense(32, activation='relu')(z) 
#     z = tf.keras.layers.Dense(32, activation='relu')(z) 
#     z = tf.keras.layers.Dense(32, activation='relu')(z) 
#     output = tf.keras.layers.Dense(200, activation='linear')(z) 

#     return tf.keras.Model(inputs=[main_input, photo_input], outputs=[output])


def CNN_DNN_1ear():
    """
    CNN-DNN hybrid model for predicting HRTF of one ear.
    Takes anthropometric features and a single grayscale ear photo (32x32).
    Architecture is based on best parameters found by Optuna.

    Returns:
        tf.keras.Model: A model predicting a (200,) HRTF vector.
    """
    main_input = tf.keras.layers.Input(shape=(19,), name='main_input')
    x = tf.keras.layers.Dense(48, activation='relu')(main_input)
    x = tf.keras.layers.Dense(32, activation='relu')(x) 
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    anthro_out = tf.keras.layers.Dense(8, activation='linear')(x)

    photo_input = tf.keras.layers.Input(shape=(32,32,1), name='photo_input')
    y = tf.keras.layers.Conv2D(32, (3, 3), activation='relu')(photo_input)
    y = tf.keras.layers.MaxPooling2D((2, 2))(y)
    y = tf.keras.layers.Conv2D(24, (3, 3), activation='relu')(y)
    y = tf.keras.layers.MaxPooling2D((2, 2))(y)
    y = tf.keras.layers.Flatten()(y)
    photo_output = tf.keras.layers.Dense(8, activation='relu')(y)

    z = tf.keras.layers.concatenate([anthro_out, photo_output])
    z = tf.keras.layers.Dense(32, activation='relu')(z) 
    z = tf.keras.layers.Dense(32, activation='relu')(z) 
    z = tf.keras.layers.Dense(32, activation='relu')(z) 
    output = tf.keras.layers.Dense(200, activation='linear')(z)

    return tf.keras.Model(inputs=[main_input, photo_input], outputs=[output])


def CNN_DNN_2ear():
    """
    CNN-DNN hybrid model for predicting HRTFs of both ears.
    Takes anthropometric features and two grayscale images (left and right ears).
    Outputs a concatenated HRTF vector of size 400 (200 per ear).

    Returns:
        tf.keras.Model: A model with 3 inputs and one (400,) output.
    """
    main_input = tf.keras.layers.Input(shape=(19,), name='main_input')
    x = tf.keras.layers.Dense(32, activation='relu')(main_input)
    x = tf.keras.layers.Dense(32, activation='relu')(x) 
    x = tf.keras.layers.Dense(32, activation='relu')(x)
    anthro_out = tf.keras.layers.Dense(8, activation='linear')(x)

    photo_input_left = tf.keras.layers.Input(shape=(32,32,1), name='photo_input_left')
    y = tf.keras.layers.Conv2D(16, (3, 3), activation='relu')(photo_input_left)
    y = tf.keras.layers.MaxPooling2D((2, 2))(y)
    y = tf.keras.layers.Conv2D(16, (3, 3), activation='relu')(y)
    y = tf.keras.layers.MaxPooling2D((2, 2))(y)
    y = tf.keras.layers.Flatten()(y)
    photo_output_left = tf.keras.layers.Dense(8, activation='relu')(y)

    photo_input_right = tf.keras.layers.Input(shape=(32,32,1), name='photo_input_right')
    r = tf.keras.layers.Conv2D(16, (3, 3), activation='relu')(photo_input_right)
    r = tf.keras.layers.MaxPooling2D((2, 2))(r)
    r = tf.keras.layers.Conv2D(16, (3, 3), activation='relu')(r)
    r = tf.keras.layers.MaxPooling2D((2, 2))(r)
    r = tf.keras.layers.Flatten()(r)
    photo_output_right = tf.keras.layers.Dense(8, activation='relu')(r)

    z = tf.keras.layers.concatenate([anthro_out, photo_output_left, photo_output_right])
    z = tf.keras.layers.Dense(32, activation='relu')(z) 
    z = tf.keras.layers.Dense(32, activation='relu')(z) 
    z = tf.keras.layers.Dense(32, activation='relu')(z) 
    output = tf.keras.layers.Dense(400, activation='linear')(z)

    return tf.keras.Model(inputs=[main_input, photo_input_left, photo_input_right], outputs=[output])


def DNN_1ear():
    """
    Deep Neural Network (DNN) model for predicting the HRTF of one ear.
    Takes a flat input vector of 29 values (elevation, azimuth + anthropometry + pinna + theta).
    No image is used.

    Returns:
        tf.keras.Model: A model predicting a (200,) HRTF vector.
    """
    main_input = tf.keras.layers.Input(shape=(29,), name='main_input')
    x = tf.keras.layers.Dense(64, activation='relu')(main_input)
    x = tf.keras.layers.Dense(64, activation='relu')(x) 
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x) 
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    output = tf.keras.layers.Dense(200, activation='linear')(x)

    return tf.keras.Model(inputs=[main_input], outputs=[output])


def DNN_2ear():
    """
    Deep Neural Network (DNN) model for predicting the HRTFs of both ears.
    Input is a flat 39-length vector (includes elevation, azimuth, body, and both ears' pinna + theta).
    No images are used.

    Returns:
        tf.keras.Model: A model predicting a (400,) concatenated HRTF vector.
    """
    main_input = tf.keras.layers.Input(shape=(39,), name='main_input')
    x = tf.keras.layers.Dense(64, activation='relu')(main_input)
    x = tf.keras.layers.Dense(64, activation='relu')(x) 
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x) 
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    output = tf.keras.layers.Dense(400, activation='linear')(x)

    return tf.keras.Model(inputs=[main_input], outputs=[output])