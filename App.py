from flask import Flask,request,render_template,redirect, url_for
import os
import cv2
from werkzeug.utils import secure_filename
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
initializer = tf.keras.initializers.RandomNormal()
tensor = initializer(shape=(3, 3), dtype=tf.float32)

import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE
from tensorflow.keras.applications import VGG16, VGG19, Xception, DenseNet121, DenseNet169, DenseNet201
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.densenet import preprocess_input


app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/admin")
def admin():
    return render_template("AdminApp/Login.html")

@app.route('/AdminAction', methods=['POST'])
def AdminAction():
    if request.method == 'POST':
        username=request.form['username']
        password=request.form['password']

        if username=='Admin' and password=='Admin':
            return render_template("AdminApp/AdminHome.html")
        else:
            context={'msg':'Login Failed..!!'}
            return render_template("AdminApp/AdminLogin.html",**context)

@app.route('/home')
def home():
    return render_template("AdminApp/AdminHome.html")



global plant_path,weed_path
@app.route("/Upload")
def Upload():
    global plant_path, weed_path
    plant_path = "Dataset/Plant"
    weed_path = "Dataset/Weed"
    return render_template("AdminApp/AdminHome.html",msg="Datasets Loaded Successfully..!!")

def load_images_and_labels(base_path):
    data, labels = [], []
    for category in os.listdir(base_path):
        category_path = os.path.join(base_path, category)
        if os.path.isdir(category_path):
            for img_name in os.listdir(category_path):
                img_path = os.path.join(category_path, img_name)
                img = cv2.imread(img_path)
                img = cv2.resize(img, (224, 224))
                data.append(img)
                labels.append(category)
    return np.array(data), np.array(labels)

global X_train, X_test, y_train, y_test,X_train_flat,X_test_flat,plant_path,weed_path,labels
@app.route("/Preprocessing")
def Preprocessing():
    global X_train, X_test, y_train, y_test,X_train_flat,X_test_flat,plant_path,weed_path,labels

    plant_data, plant_labels = load_images_and_labels(plant_path)
    weed_data, weed_labels = load_images_and_labels(weed_path)
    data = np.vstack((plant_data, weed_data))
    labels = np.concatenate((plant_labels, weed_labels))

    # Encode labels
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(labels)
    np.save("Model/label_encoder.npy", label_encoder.classes_)
    # Normalize images
    data = data.astype('float32') / 255.0

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42, stratify=labels)

    # Apply SMOTE
    smote = SMOTE()
    X_train, y_train = smote.fit_resample(X_train.reshape(len(X_train), -1), y_train)
    X_train = X_train.reshape(-1, 224, 224, 3)

    # Train ML models
    scaler = StandardScaler()
    X_train_flat = scaler.fit_transform(X_train.reshape(len(X_train), -1))
    X_test_flat = scaler.transform(X_test.reshape(len(X_test), -1))
    joblib.dump(scaler, "Model/scaler.pkl")
    context={'train':len(X_train),'test':len(X_test)}
    return render_template('AdminApp/Preprocess.html',**context)

@app.route("/GenerateML_Model")
def GenerateML_Model():
    model_files = ["Model/rf_model.pkl","Model/ann_model.pkl"]
    if all(os.path.exists(file) for file in model_files):
        return render_template('AdminApp/AdminHome.html',
                               msg="All Machine Learning Models Already Generated And Saved in Model Folder")
    else:

        rf_model = RandomForestClassifier(n_estimators=100)
        rf_model.fit(X_train_flat, y_train)
        joblib.dump(rf_model, "Model/rf_model.pkl")

        ann_model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500)
        ann_model.fit(X_train_flat, y_train)
        joblib.dump(ann_model, "Model/ann_model.pkl")

    return render_template('AdminApp/AdminHome.html',msg="All Machine Learning Models Generated And Stored in Model Folder")

def train_dl_model(base_model, name):
    global labels
    base = base_model(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    x = Flatten()(base.output)
    x = Dense(128, activation='relu')(x)
    x = Dense(len(np.unique(labels)), activation='softmax')(x)
    model = Model(inputs=base.input, outputs=x)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    output=""
    if os.path.exists(f"Model/{name}.h5"):
        output="DenseNet201 Deep Learning Model Already Generate"
        print(f"Model/{name}.h5 Model Saved")
    else:
        output="DenseNet201 Deep Learning Model Generated And Stored in Model Folder"
        model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))
        model.save(f"Model/{name}.h5")
    return output

@app.route("/GenerateDL_Model")
def GenerateDL_Model():
    output=train_dl_model(DenseNet201, "densenet201")
    return render_template('AdminApp/AdminHome.html',
                           msg=output)

@app.route('/UploadImage')
def UploadImage():
    return render_template('AdminApp/UploadImage.html')

# Set upload folder
UPLOAD_FOLDER = 'Static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure upload folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


@app.route('/UploadAction', methods=['POST'])
def UploadAction():
    if 'image' not in request.files:
        return "No file part", 400

    myfile = request.files['image']

    if myfile.filename == '':
        return "No selected file", 400

    # Save file securely
    filename = secure_filename(myfile.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    myfile.save(file_path)

    # Read image using OpenCV
    image = cv2.imread(file_path)
    if image is None:
        return "Error loading image", 500

    # Resize image to 224x224 pixels
    resized_image = cv2.resize(image, (224, 224))

    # Save resized image
    resized_filename = f"resized_{filename}"
    resized_file_path = os.path.join(app.config['UPLOAD_FOLDER'], resized_filename)
    cv2.imwrite(resized_file_path, image)

    # Display resized image
    cv2.imshow('Resized Image', resized_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Pass the resized image URL to the template
    return render_template('AdminApp/UploadImage.html', data="Image Uploaded & Resized Successfully",
                           image_url=url_for('static', filename=f'uploads/{resized_filename}'))

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load DenseNet201 model from the 'Model' folder in a TF1 session
model_path = "Model/densenet201.h5"
#model_path ="Model/ann_model.h5"

global graph, session
session = tf.Session()
graph = tf.get_default_graph()

with session.as_default():
    with graph.as_default():
        model = load_model(model_path)  # Load the model
        session.run(tf.global_variables_initializer())

@app.route("/Classify")
def Classify():
    # Define class and subclass mapping
    class_mapping = {
        0: ("Plant", "Healthy"),
        1: ("Plant", "Powdery"),
        2: ("Plant", "Rust"),
        3: ("Weed", "PalmerAmaranth"),
        4: ("Weed", "SpottedSpurge"),
        5: ("Weed", "Swinecress")
    }

    # Get the most recently uploaded (resized) image
    files = [f for f in os.listdir(UPLOAD_FOLDER) if f.startswith("resized_")]
    if not files:
        return "No uploaded images found", 400

    # Sort files by modification time and get the latest one
    files.sort(key=lambda f: os.path.getmtime(os.path.join(UPLOAD_FOLDER, f)), reverse=True)
    latest_image_path = os.path.join(UPLOAD_FOLDER, files[0])

    # Read and preprocess the image
    img = cv2.imread(latest_image_path)
    if img is None:
        return "Error loading image", 500

    img = cv2.resize(img, (224, 224))  # Resize for DenseNet201
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    img = img.astype('float32') / 255.0  # Normalize (as preprocess_input() may not work in TF1.14)

    # Run inference inside the correct session
    with session.as_default():
        with graph.as_default():
            predictions = model.predict(img)  # Make prediction
            predicted_class = np.argmax(predictions, axis=1)[0]

    # Get class and subclass names
    class_name, subclass_name = class_mapping.get(predicted_class, ("Unknown", "Unknown"))

    # Overlay class and subclass on image
    img_display = cv2.imread(latest_image_path)  # Reload original image for overlay
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_position1 = (20, 40)  # Position for main class
    text_position2 = (20, 80)  # Position for subclass

    cv2.putText(img_display, f"Class: {class_name}", text_position1, font, 1, (0, 255, 0), 2)
    cv2.putText(img_display, f"Subclass: {subclass_name}", text_position2, font, 1, (0, 255, 0), 2)

    # Save the image with prediction text
    result_filename = f"predicted_{files[0]}"
    result_filepath = os.path.join(UPLOAD_FOLDER, result_filename)
    cv2.imwrite(result_filepath, img_display)

    #Display the image using imshow
    cv2.imshow("Classification Result", img_display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()



    # Return classified image URL
    return render_template('AdminApp/Results.html',data=f"Predicted Class: {class_name}, Subclass: {subclass_name}",
                           image_url=url_for('static', filename=f'uploads/{result_filename}'))



if __name__ == '__main__':
    app.run(debug=True)
