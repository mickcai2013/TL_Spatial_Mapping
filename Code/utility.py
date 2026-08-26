import tensorflow as tf
from keras.saving import register_keras_serializable

@register_keras_serializable(package="Custom", name="mse_loss")
def mse_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))

@register_keras_serializable(package="Custom", name="ccc")
def ccc(y_true, y_pred):
    uy = tf.reduce_mean(y_true)
    ux = tf.reduce_mean(y_pred)
    sxy = tf.reduce_mean((y_true - uy) * (y_pred - ux))
    sy = tf.reduce_mean(tf.square(y_true - uy))
    sx = tf.reduce_mean(tf.square(y_pred - ux))
    return (2.0 * sxy) / (sy + sx + tf.square(uy - ux) + 1e-12)

@register_keras_serializable(package="Custom", name="r2_metric")
def r2_metric(y_true, y_pred):
    ss_res = tf.reduce_mean(tf.square(y_true - y_pred))
    ss_tot = tf.reduce_mean(tf.square(y_true - tf.reduce_mean(y_true)))
    return 1 - ss_res / (ss_tot + 1e-12)

@register_keras_serializable(package="Custom", name="ccc_loss")
def ccc_loss(y_true, y_pred):
    return 1.0 - ccc(y_true, y_pred)

def get_loss():
    return ccc_loss