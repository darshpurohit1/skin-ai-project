import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# 1. Photos load karne ka setup
# Hum 'rescale' kar rahe hain taaki AI ko samajhne mein aasani ho
train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_generator = train_datagen.flow_from_directory(
    'data/train',
    target_size=(150, 150),
    batch_size=4, # Chhota batch taaki computer hang na ho
    class_mode='categorical',
    subset='training'
)

# 2. AI ka Dimaag (CNN Model)
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(3, activation='softmax') 
])

# 3. Training Logic
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# AI ko sikhana shuru karein (Sirf 5 epochs rakhe hain abhi)
print("Training shuru ho rahi hai...")
model.fit(train_generator, epochs=20)

# 4. Model ko save karna
model.save('skin_model.h5')
print("Mubarak ho! 'skin_model.h5' file ban gayi hai.")