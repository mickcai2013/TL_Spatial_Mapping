import tensorflow as tf

def ccc(y_true, y_pred):
    uy = tf.reduce_mean(y_true)
    ux = tf.reduce_mean(y_pred)
    sxy = tf.reduce_mean((y_true - uy) * (y_pred - ux))
    sy = tf.reduce_mean(tf.square(y_true - uy))
    sx = tf.reduce_mean(tf.square(y_pred - ux))
    return (2.0 * sxy) / (sy + sx + tf.square(uy - ux) + 1e-8)

def reset():
    tf.keras.backend.clear_session()