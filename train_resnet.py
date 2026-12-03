import os, json, sys
import numpy as np, tensorflow as tf
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "dataset/dataset_blood_group"
IMG_SIZE, BATCH, SEED = (128, 128), 32, 42

class_names = sorted(d for d in os.listdir(DATA_DIR)
                     if os.path.isdir(os.path.join(DATA_DIR, d)))
num_classes = len(class_names)
paths, labels = [], []
for i, c in enumerate(class_names):
    for f in os.listdir(os.path.join(DATA_DIR, c)):
        paths.append(os.path.join(DATA_DIR, c, f)); labels.append(i)
print(num_classes, "classes,", len(paths), "images")

tr_p, tmp_p, tr_y, tmp_y = train_test_split(paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
va_p, te_p, va_y, te_y = train_test_split(tmp_p, tmp_y, test_size=0.50, stratify=tmp_y, random_state=SEED)

def load(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.image.rgb_to_grayscale(img)
    img.set_shape(IMG_SIZE + (1,))
    return img, label

def make_ds(p, y, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((p, y)).map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if shuffle: ds = ds.shuffle(1000, seed=SEED)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

train_ds, val_ds, test_ds = make_ds(tr_p, tr_y, True), make_ds(va_p, va_y), make_ds(te_p, te_y)

base = tf.keras.applications.ResNet50V2(include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,))
base.trainable = False
inp = layers.Input(shape=IMG_SIZE + (1,))
x = layers.RandomRotation(0.05)(inp)
x = layers.RandomZoom(0.1)(x)
x = layers.Concatenate()([x, x, x])
x = layers.Rescaling(1/127.5, offset=-1)(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
out = layers.Dense(num_classes, activation="softmax")(x)
model = tf.keras.Model(inp, out)

model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", ["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=10)

base.trainable = True
model.compile(tf.keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", ["accuracy"])
cb = [tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
      tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)]
model.fit(train_ds, validation_data=val_ds, epochs=40, callbacks=cb)

print("Test accuracy:", model.evaluate(test_ds)[1])
y_pred = np.argmax(model.predict(test_ds), axis=1)
print(classification_report(te_y, y_pred, target_names=class_names))

model.save("blood_resnet.keras")
json.dump(class_names, open("class_names.json", "w"))