import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint
import os

# ✅ Dataset path
dataset_path = "datasets/asl_alphabet_train"

# ✅ Optimized parameters for faster training
IMAGE_SIZE = (128, 128)  # smaller input = faster
BATCH_SIZE = 8            # keep low for limited RAM
EPOCHS = 3                # quick test, increase later for accuracy

# ✅ Data preprocessing with augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.1,
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    horizontal_flip=True
)

# ✅ Train generator
train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

# ✅ Validation generator
val_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# ✅ Load MobileNetV2 (pretrained on ImageNet)
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
)
base_model.trainable = False  # freeze entire base

# ✅ Custom top layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)  # smaller dense = faster
x = Dropout(0.3)(x)
predictions = Dense(26, activation='softmax')(x)  # A-Z

model = Model(inputs=base_model.input, outputs=predictions)

# ✅ Compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ✅ Save directory
os.makedirs("model", exist_ok=True)

# ✅ Checkpoint to save best model in .keras format
checkpoint = ModelCheckpoint(
    "model/asl_mobilenetv2_best.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

# ✅ Train model
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    steps_per_epoch=len(train_generator),
    validation_steps=len(val_generator),
    callbacks=[checkpoint]
)

# ✅ Save final model in .keras format
model.save("model/asl_mobilenetv2_final.keras")

print("\n✅ Model training complete!")
print("   Best model: model/asl_mobilenetv2_best.keras")
print("   Final model: model/asl_mobilenetv2_final.keras")
