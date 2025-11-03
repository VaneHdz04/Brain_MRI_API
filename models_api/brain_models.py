
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib
matplotlib.use('Agg')  # Debe ir **antes** de importar pyplot
import matplotlib.pyplot as plt
from django.conf import settings


import zipfile
import cv2
from skimage import io
import tensorflow as tf
from tensorflow.python.keras import Sequential
from tensorflow.keras import layers, optimizers
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.resnet50 import ResNet50
from tensorflow.keras.layers import *
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.initializers import glorot_uniform
from tensorflow.keras.utils import plot_model
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint, LearningRateScheduler
from IPython.display import display
from tensorflow.keras import backend as K
from sklearn.preprocessing import StandardScaler, normalize
import os
import glob
import random

def cargar_datos_brain_mri():
    
    

    # Esta línea solo es útil en notebooks, puedes dejarla o quitarla
    #%matplotlib inline

    # === RUTA LOCAL AL DATASET ===

    dataset_path = r"/home/vane/Descargas/Documentos/PLYF/clase/Brain_MRI"  

    # Verificamos que existe
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"La ruta '{dataset_path}' no existe. Verifica la ubicación del dataset.")

    # Cambiamos al directorio del dataset
    os.chdir(dataset_path)

    #### Cargar los datos que contienen la ruta a nuestro conjunto de datos de resonancia magnética cerebral con su máscara correspondiente
    brain_df = pd.read_csv('data_mask.csv')
    brain_df.head(100)

    brain_df_copy = brain_df.copy()

    brain_df_copy.head()

    brain_df_copy.shape

    my_data = [brain_df, brain_df_copy]

    brain_df1 = pd.concat(my_data)
    brain_df1.shape

    brain_df1.head()

    ## REALIZACIÓN DE VISUALIZACIÓN DE DATOS
    # Comprobando si los datos contienen valores nulos
    brain_df1.isnull().sum()

    brain_df1.image_path # MRI Image paths

    brain_df1.mask_path # Mask Paths

    # Devolvemos los DataFrames principales por si se desean usar en otra parte del código
    return brain_df, brain_df_copy, brain_df1

def entrenar_modelo_alexnet(brain_df1):
    # REALIZACIÓN DE REDES NEURONALES CONVOLUCIONALES Y APRENDIZAJE POR TRANSFERENCIA UTILIZANDO EL MODELO ALEXNET
    ### ENTRENÉMOS UN MODELO CLASIFICADOR PARA DETECTAR SI EXISTE O NO UN TUMOR EN EL CEREBRO
    # Eliminemos la columna de ID del paciente, ya que no es relevante para nuestro modelo
    my_brain_df = brain_df1.drop('patient_id', axis=1)
    my_brain_df.head()

    my_brain_df.shape

    # Convierte los datos de la columna "mask" a formato de cadena para usar el modo categórico en `flow_from_dataframe`
    my_brain_df['mask'] = my_brain_df['mask'].apply(lambda x: str(x))

    # Dividir los datos en datos de entrenamiento y prueba
    from sklearn.model_selection import train_test_split

    train, test = train_test_split(my_brain_df, test_size = 0.1)

    # crear un generador de imágenes
    from keras_preprocessing.image import ImageDataGenerator

    # Crea un generador de datos que escale los datos de 0 a 1 y realice una división de validación de 0.1
    datagen = ImageDataGenerator(rescale=1./255., validation_split = 0.1)

    train_generator=datagen.flow_from_dataframe(
    dataframe=train,
    directory= './',
    x_col='image_path',
    y_col='mask',
    subset="training",
    batch_size=30,
    shuffle=True,
    class_mode="categorical",
    target_size=(256,256))


    valid_generator=datagen.flow_from_dataframe(
    dataframe=train,
    directory= './',
    x_col='image_path',
    y_col='mask',
    subset="validation",
    batch_size=30,
    shuffle=True,
    class_mode="categorical",
    target_size=(256,256))

    # Create a data generator for test images
    test_datagen=ImageDataGenerator(rescale=1./255.)

    test_generator=test_datagen.flow_from_dataframe(
    dataframe=test,
    directory= './',
    x_col='image_path',
    y_col='mask',
    batch_size=30,
    shuffle=False,
    class_mode='categorical',
    target_size=(256,256))

    # Implementación moderna de AlexNet

    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Dense, Activation, Dropout, Flatten,
        Conv2D, MaxPooling2D, BatchNormalization
    )
    import numpy as np
    import seaborn as sns
    import matplotlib.pyplot as plt
    import tensorflow as tf

    # Fijar semilla para reproducibilidad
    np.random.seed(1000)

    # Instanciación del modelo
    AlexNet = Sequential()

    # 1ª Capa convolucional
    AlexNet.add(Conv2D(filters=96, input_shape=(256, 256, 3), kernel_size=(11, 11), strides=(4, 4), padding='same'))
    AlexNet.add(BatchNormalization())
    AlexNet.add(Activation('relu'))
    AlexNet.add(MaxPooling2D(pool_size=(3, 3), strides=(2, 2), padding='same'))

    # 2ª Capa convolucional
    AlexNet.add(Conv2D(filters=256, kernel_size=(5, 5), strides=(1, 1), padding='same'))
    AlexNet.add(BatchNormalization())
    AlexNet.add(Activation('relu'))
    AlexNet.add(MaxPooling2D(pool_size=(3, 3), strides=(2, 2), padding='same'))

    # 3ª Capa convolucional
    AlexNet.add(Conv2D(filters=384, kernel_size=(3, 3), strides=(1, 1), padding='same'))
    AlexNet.add(BatchNormalization())
    AlexNet.add(Activation('relu'))

    # 4ª Capa convolucional
    AlexNet.add(Conv2D(filters=384, kernel_size=(3, 3), strides=(1, 1), padding='same'))
    AlexNet.add(BatchNormalization())
    AlexNet.add(Activation('relu'))

    # 5ª Capa convolucional
    AlexNet.add(Conv2D(filters=256, kernel_size=(3, 3), strides=(1, 1), padding='same'))
    AlexNet.add(BatchNormalization())
    AlexNet.add(Activation('relu'))
    AlexNet.add(MaxPooling2D(pool_size=(3, 3), strides=(2, 2), padding='same'))

    # Paso a capa totalmente conectada
    AlexNet.add(Flatten())

    # 1ª Capa densa
    AlexNet.add(Dense(4096))
    AlexNet.add(BatchNormalization())
    AlexNet.add(Activation('relu'))
    AlexNet.add(Dropout(0.5))

    # 2ª Capa densa
    AlexNet.add(Dense(4096))
    AlexNet.add(BatchNormalization())
    AlexNet.add(Activation('relu'))
    AlexNet.add(Dropout(0.5))

    # 3ª Capa densa
    AlexNet.add(Dense(1000))
    AlexNet.add(BatchNormalization())
    AlexNet.add(Activation('relu'))
    AlexNet.add(Dropout(0.5))

    # Capa de salida (2 clases)
    AlexNet.add(Dense(2, activation='softmax'))

    # Mostrar resumen
    AlexNet.summary()

    # Compilando el modelo
    AlexNet.compile(loss = 'categorical_crossentropy', optimizer= 'adam', metrics=['accuracy'])

    from keras.callbacks import ReduceLROnPlateau, EarlyStopping

    # Recocedor de tasa de aprendizaje
    lrr = ReduceLROnPlateau(
        monitor='val_accuracy',  # cambio de val_acc a val_accuracy
        patience=4,
        min_lr=1e-5,
        mode='max',              # porque queremos maximizar accuracy
        verbose=1
    )

    # Parada anticipada
    earlystopping = EarlyStopping(
        monitor='val_loss',
        mode='min',
        verbose=1,
        patience=20
    )

    #Definición de los parámetros
    batch_size= 100
    epochs=1 # cambialo por 15 o 20
    learn_rate=.001


    history = AlexNet.fit(
        train_generator,
        epochs=epochs,
        steps_per_epoch=train_generator.n // 30,
        validation_data=valid_generator,
        validation_steps=valid_generator.n // 30,
        callbacks=[lrr],
        verbose=1
    )

    # Guarda la arquitectura del modelo en un archivo JSON para su uso futuro

    model_json = AlexNet.to_json()
    with open("classifier-alexnet_0-model.json","w") as json_file:
      json_file.write(model_json)
      
    # Cargar el modelo preentrenado (en lugar de entrenar el modelo durante más de 1 hora)
    with open('classifier-alexnet_0-model.json', 'r') as json_file:
        json_savedModel= json_file.read()
    # cargar el modelo
    model = tf.keras.models.model_from_json(json_savedModel)
    #Amodel.load_weights('weights.hdf5')
    model.compile(loss = 'categorical_crossentropy', optimizer='adam', metrics= ["accuracy"])

    ## EVALUAR EL DESEMPEÑO DEL MODELO ENTRENADO

    # hacer predicción

    test_predict = AlexNet.predict(test_generator,
                                steps = test_generator.n // 30,
                                verbose =1)

    test_predict[:10]

    # Obtener la clase predicha a partir de la predicción del modelo
    predict = []

    for i in test_predict:
      predict.append(str(np.argmax(i)))

    predict = np.asarray(predict)

    predict

    # Obtener la clase predicha a partir de la predicción del modelo
    original = np.asarray(test['mask'])[:len(predict)]
    len(original)

    # Obtener la precisión del modelo
    from sklearn.metrics import accuracy_score

    accuracy = accuracy_score(original, predict)
    #print(f'The Accuracy score is: {accuracy*100:.2f}%')
    alexnet_accuracy = accuracy * 100
    print(f"🔹 Accuracy del modelo AlexNet: {alexnet_accuracy:.2f}%")


    # Graficar la matriz de confusión
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(original, predict)
    import os
    plots_dir = os.path.join(settings.BASE_DIR, "models_api", "static", "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Graficar la matriz de confusión
    plt.figure(figsize=(7,7))
    sns.heatmap(cm, annot=True)
    plt.savefig(os.path.join(plots_dir, "alexnet_confusion_matrix.png"), dpi=300, bbox_inches='tight')
    plt.close()

    from sklearn.metrics import classification_report

    report = classification_report(original, predict, labels = [0,1])
    print(report)

    plt.plot(history.history['loss'], color='red', label='Perdidas durante el entrenamiento')
    plt.plot(history.history['val_loss'], color='blue', label='Perdidas durante las validaciones')
    plt.title('Gráfico sobre perdidas en el modelo')
    plt.legend()
    plt.savefig(os.path.join(plots_dir, "alexnet_loss_plot.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # Graficar la precisión
    plt.plot(history.history['accuracy'], color='red', label='Precisión del entrenamiento')
    plt.plot(history.history['val_accuracy'], color='blue', label='Precisión de la validación')
    plt.title('Grafico de precisión del modelo-AlexNet')
    plt.legend()
    plt.savefig(os.path.join(plots_dir, "alexnet_accuracy_plot.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    
    # Vamos a crear un modelo de segmentación para localizar el tumor. Es decir, para mostrar su ubicación en la imagen.
    # Recargamos nuestro marco de datos de tumores cerebrales por resonancia magnética
    brain_df_seg = pd.read_csv('data_mask.csv')
    brain_df_seg.head()

    # Obtener el dataframe que contiene las resonancias magnéticas con máscaras asociadas. Enssencuall, imágenes de resonancia magnética no saludables
    brain_df_mask = brain_df_seg[brain_df_seg['mask'] == 1]
    brain_df_mask.shape

    # Dividir los datos en datos de entrenamiento y prueba
    from sklearn.model_selection import train_test_split

    X_train, X_val = train_test_split(brain_df_mask, test_size=0.1)
    X_test, X_val = train_test_split(X_val, test_size=0.5)

    # Crea listas separadas para imageId y classId para pasarlas al generador.
    # Porque vamos a entrenar nuestro modelo con la entrada y la salida. La entrada será nuestra imagen de resonancia magnética y
    # la salida será la máscara.
    train_ids = list(X_train.image_path)
    train_mask = list(X_train.mask_path)

    val_ids = list(X_val.image_path)
    val_mask= list(X_val.mask_path)

    #El archivo de utilidades contiene el código para la función de pérdida personalizada y el generador de datos personalizado.
    from models_api.utilities  import DataGenerator

    # crear generadores de imágenes
    training_generator = DataGenerator(train_ids,train_mask)
    validation_generator = DataGenerator(val_ids,val_mask)

    ### Creación de un bloque residual y una capa de sobremuestreo
    def resblock(X, f):
      # hacer una copia de la entrada
      X_copy = X
      # camino principal
      X = Conv2D(f, kernel_size = (1,1) ,strides = (1,1),
                kernel_initializer ='he_normal')(X)
      X = BatchNormalization()(X)
      X = Activation('relu')(X)
      X = Conv2D(f, kernel_size = (3,3), strides =(1,1),
                padding = 'same', kernel_initializer ='he_normal')(X)
      X = BatchNormalization()(X)
      # Camino corto
      X_copy = Conv2D(f, kernel_size = (1,1), strides =(1,1),
                      kernel_initializer ='he_normal')(X_copy)
      X_copy = BatchNormalization()(X_copy)
      # Sumando la salida de la ruta principal y la ruta corta.
      X = Add()([X,X_copy])
      X = Activation('relu')(X)
      return X

    # Función para aumentar la escala y concatenar los valores pasados
    def upsample_concat(x, skip):
      x = UpSampling2D((2,2))(x)
      merge = Concatenate()([x, skip])
      return merge

    ### Ahora, tras construir nuestro bloque residual y el sobremuestreo, estamos listos para construir nuestra red ResuNet.
    input_shape = (256,256,3)
    X_input = Input(input_shape)

    # CONTRACCIÓN O CODIFICACIÓN
    conv1_in = Conv2D(16,3,activation= 'relu', padding = 'same', kernel_initializer ='he_normal')(X_input)
    conv1_in = BatchNormalization()(conv1_in)
    conv1_in = Conv2D(16,3,activation= 'relu', padding = 'same', kernel_initializer ='he_normal')(conv1_in)
    conv1_in = BatchNormalization()(conv1_in)
    pool_1 = MaxPool2D(pool_size = (2,2))(conv1_in)

    conv2_in = resblock(pool_1, 32)
    pool_2 = MaxPool2D(pool_size = (2,2))(conv2_in)

    conv3_in = resblock(pool_2, 64)
    pool_3 = MaxPool2D(pool_size = (2,2))(conv3_in)

    conv4_in = resblock(pool_3, 128)
    pool_4 = MaxPool2D(pool_size = (2,2))(conv4_in)

    conv5_in = resblock(pool_4, 256)

    # DECODIFICACIÓN
    up_1 = upsample_concat(conv5_in, conv4_in)
    up_1 = resblock(up_1, 128)
    up_2 = upsample_concat(up_1, conv3_in)
    up_2 = resblock(up_2, 64)
    up_3 = upsample_concat(up_2, conv2_in)
    up_3 = resblock(up_3, 32)
    up_4 = upsample_concat(up_3, conv1_in)
    up_4 = resblock(up_4, 16)

    # Salida final
    output = Conv2D(1, (1,1), padding = "same", activation = "sigmoid")(up_4)
    model_seg = Model(inputs = X_input, outputs = output )
    model_seg.summary()

    ### Entrenamiento del modelo ResUNet
    from models_api.utilities  import tversky as tversky_original
    def tversky(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        return tversky_original(y_true, y_pred)
    def focal_tversky(y_true, y_pred, gamma=0.75):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        pt_1 = tversky(y_true, y_pred)
        return K.pow((1 - pt_1), gamma)
    adam = tf.keras.optimizers.Adam(learning_rate=0.001, epsilon=0.1)
    model_seg.compile(optimizer=adam, loss=focal_tversky, metrics=[tversky])

    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    earlystopping = EarlyStopping(monitor='val_loss', mode='min', verbose=1, patience=20)
    checkpointer = ModelCheckpoint(filepath="ResUNet-weights.keras", verbose=1, save_best_only=True)

    history1 = model_seg.fit(
        training_generator,
        epochs=1, # cambialo por 20 o 30
        validation_data=validation_generator,
        callbacks=[checkpointer, earlystopping]
    )

    # Guardar las gráficas
    import os

    # Carpeta para guardar los plots
    plots_dir = os.path.join(settings.BASE_DIR, "models_api", "static", "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Loss plot
    plt.plot(history1.history['loss'], color='red', label='Perdidas en la segmentación')
    plt.plot(history1.history['val_loss'], color='blue', label='Perdidas en las validaciones')
    plt.title('Gráfico de perdidas de segmentación en el modelo')
    plt.legend()
    plt.savefig(os.path.join(plots_dir, "resunet_loss_plot.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # Accuracy plot
    plt.plot(history1.history['tversky'], color='red', label='Precisión de la segmentación')
    plt.plot(history1.history['val_tversky'], color='blue', label='Precisión de las validaciones')
    plt.title('Gráfico de precisión de segmentación del modelo-ResuNet')
    plt.legend()
    plt.savefig(os.path.join(plots_dir, "resunet_accuracy_plot.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # GUARDAR EL MODELO COMPLETO
    model_seg.save("ResUNet_model_complete.h5")
    print("Modelo completo guardado como 'ResUNet_model_complete.h5'")

    from models_api.utilities  import focal_tversky, tversky_loss, tversky
    custom_objects = {'focal_tversky': focal_tversky,'tversky_loss': tversky_loss,'tversky': tversky}
    model_seg = tf.keras.models.load_model("ResUNet_model_complete.h5", custom_objects=custom_objects)
    print("Modelo cargado exitosamente desde 'ResUNet_model_complete.h5'")

    adam = tf.keras.optimizers.Adam(learning_rate=0.05, epsilon=0.1)
    model_seg.compile(optimizer=adam, loss=focal_tversky, metrics=[tversky])
    print("Modelo compilado y listo para evaluar o seguir entrenando.")

    ## EVALUAR EL RENDIMIENTO DEL MODELO
    from models_api.utilities import prediction
    image_id, mask, has_mask = prediction(test, AlexNet, model_seg)
    df_pred = pd.DataFrame({'image_path': image_id,'predicted_mask': mask,'has_mask': has_mask})
    df_pred = test.merge(df_pred, on = 'image_path')

    df_pred['mask'] = df_pred['mask'].astype(int)
    df_pred['has_mask'] = df_pred['has_mask'].astype(int)
    accuracy = accuracy_score(df_pred['mask'], df_pred['has_mask'])
    #print(f'🔹 Accuracy del modelo: {accuracy:.4f}%')
    resunet_accuracy = accuracy * 100
    print(f'🔹 Accuracy del modelo ResUNet: {resunet_accuracy:.2f}%')


    
    # Comparación visual final
    count = 0
    fig, axs = plt.subplots(5, 5, figsize=(30, 30)) #corrige aqui
    for i in range(len(df_pred)):
        if df_pred['has_mask'][i] == 1 and count < 5: #15
            img = io.imread(df_pred.image_path[i])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axs[count][0].title.set_text("resonancia magnética cerebral")
            axs[count][0].imshow(img)
            mask = io.imread(df_pred.mask_path[i])
            axs[count][1].title.set_text("Máscara original")
            axs[count][1].imshow(mask)
            predicted_mask = np.asarray(df_pred.predicted_mask[i])[0].squeeze().round()
            axs[count][2].title.set_text("Máscara predicha por IA")
            axs[count][2].imshow(predicted_mask)
            img[mask == 255] = (255, 0, 0)
            axs[count][3].title.set_text("Resonancia magnética con máscara original (Verdad fundamental)")
            axs[count][3].imshow(img)
            img_ = io.imread(df_pred.image_path[i])
            img_ = cv2.cvtColor(img_, cv2.COLOR_BGR2RGB)
            img_[predicted_mask == 1] = (0, 255, 0)
            axs[count][4].title.set_text("Resonancia magnética con máscara predicha por IA")
            axs[count][4].imshow(img_)
            count += 1
    fig.tight_layout()
    plt.savefig(os.path.join(plots_dir, "resunet_comparacion_visual.png"), dpi=300, bbox_inches='tight')
    plt.close()

    


        # Retorna precisión final de AlexNet y ResUNet, junto con las rutas de las gráficas
    return {
        "alexnet_accuracy": alexnet_accuracy ,         # de clasificación
        "resunet_accuracy": resunet_accuracy,         # de segmentación (ajustaremos abajo)
        "plots": [
            "/static/plots/alexnet_confusion_matrix.png",
            "/static/plots/alexnet_loss_plot.png",
            "/static/plots/alexnet_accuracy_plot.png",
            "/static/plots/resunet_loss_plot.png",
            "/static/plots/resunet_accuracy_plot.png",
            "/static/plots/resunet_comparacion_visual.png"
        ]
    }

    
    
    
    

