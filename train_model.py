from pathlib import Path
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset'
IMG_SIZE = 160
BATCH_SIZE = 16
SEED = 42

if not DATASET.is_dir():
    raise FileNotFoundError(f'Dataset directory missing: {DATASET}. Add one subfolder per class before training.')

train_generator = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2,
)
validation_generator = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)

train_data = train_generator.flow_from_directory(
    DATASET, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
    class_mode='categorical', subset='training', seed=SEED, shuffle=True,
)
val_data = validation_generator.flow_from_directory(
    DATASET, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
    class_mode='categorical', subset='validation', seed=SEED, shuffle=False,
)
if train_data.num_classes != 6:
    raise ValueError(f'Expected six class folders, found {train_data.num_classes}: {train_data.class_indices}')

base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base.trainable = False
x = GlobalAveragePooling2D()(base.output)
x = Dense(128, activation='relu')(x)
x = Dropout(0.4)(x)
outputs = Dense(train_data.num_classes, activation='softmax')(x)
model = Model(inputs=base.input, outputs=outputs)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
callbacks = [tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)]
model.fit(train_data, validation_data=val_data, epochs=20, callbacks=callbacks)
model.save(ROOT / 'garbage_classifier.h5')
print('Class order:', train_data.class_indices)
print('Saved model:', ROOT / 'garbage_classifier.h5')
