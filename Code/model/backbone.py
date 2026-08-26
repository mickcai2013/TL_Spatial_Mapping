from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LayerNormalization, Dropout
from model.common import reset

def build_backbone_model(args, inputs):
    reset()
    inp = Input(shape=(len(inputs),), dtype='float32')

    x = LayerNormalization()(inp)
    x = Dense(90, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(60, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(30, activation='relu')(x)
    
    out = Dense(args.depths)(x)

    return Model(inp, out, name="backbone")