from flask import Flask, render_template, redirect, request
from werkzeug.utils import secure_filename
import joblib

# mysql-connector-python can fail to import in some environments (path length, missing deps)
# if so, we keep the app running without DB features.
try:
    import mysql.connector
except Exception as err:
    mysql = None
    print(f"Warning: mysql.connector import failed; database features disabled: {err}")

from sklearn.preprocessing import LabelEncoder

import os
import sys
import numpy as np
import pandas as pd


from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor

# TensorFlow is optional; image class prediction works only if installed
try

:
    from tensorflow.keras.models import load_model
except Exception as err:
    load_model = None
    print(f"Warning: TensorFlow import failed; image classification features disabled: {err}")

# Pillow is required for image preprocessing
try:
    from PIL import Image
    pil_available = True
except Exception as err:
    Image = None
    pil_available = False
    print(f"Warning: Pillow import failed; image classification disabled: {err}")

app = Flask(__name__)
app.secret_key = 'cotton'

print(f"Running Flask with Python executable: {sys.executable}")
print(f"Pillow available: {pil_available}")

app.config['UPLOAD_FOLDER'] = os.path.join(app.root_path, 'static', 'uploads')

# Try to connect to MySQL, but allow app to start even if connection fails
if mysql is None:
    print("Warning: mysql.connector not available, database connection disabled.")
    mydb = None
else:
    try:
        mydb = mysql.connector.connect(
            host="localhost",
            user="root",
            password="",
            port="3306",
            database='cotton'
        )
    except mysql.connector.errors.Error as err:
        print(f"Warning: Could not connect to MySQL database: {err}")
        print("Starting app without database connection. Database features will not work until MySQL is started.")
        mydb = None

USERS_FALLBACK_FILE = 'users.json'

if mydb:
    mycursor = mydb.cursor()
else:
    mycursor = None


def _load_users_from_file():
    if os.path.exists(USERS_FALLBACK_FILE):
        try:
            return pd.read_json(USERS_FALLBACK_FILE)
        except Exception:
            return pd.DataFrame(columns=['name', 'email', 'password'])
    return pd.DataFrame(columns=['name', 'email', 'password'])


def _save_users_to_file(df):
    df.to_json(USERS_FALLBACK_FILE, orient='records', force_ascii=False)


fallback_users = _load_users_from_file()


def executionquery(query, values):
    global fallback_users
    if mycursor is None:
        print("Warning: Database not connected. Using fallback users file.")
        new_row = pd.DataFrame([{'name': values[0], 'email': values[1], 'password': values[2]}])
        fallback_users = pd.concat([fallback_users, new_row], ignore_index=True)
        _save_users_to_file(fallback_users)
        return
    try:
        mycursor.execute(query, values)
        mydb.commit()
    except Exception as err:
        print(f"Database error: {err}. Falling back to users.json.")
        # For reliability, keep registration working if DB write fails.
        new_row = pd.DataFrame([{'name': values[0], 'email': values[1], 'password': values[2]}])
        fallback_users = pd.concat([fallback_users, new_row], ignore_index=True)
        _save_users_to_file(fallback_users)
    return


def retrivequery1(query, values):
    if mycursor is None:
        print("Warning: Database not connected. Using fallback users file.")
        match = fallback_users.loc[fallback_users['email'] == values[0]]
        return [[row['password']] for _, row in match.iterrows()]
    try:
        mycursor.execute(query, values)
        data = mycursor.fetchall()
        return data
    except Exception as err:
        print(f"Database error: {err}")
        return []


def get_all_users():
    if mycursor is None:
        return fallback_users.to_dict('records')
    try:
        mycursor.execute("SELECT name,email,password FROM users")
        data = mycursor.fetchall()
        return [{'name': r[0], 'email': r[1], 'password': r[2]} for r in data]
    except Exception as err:
        print(f"Database error: {err}")
        return []


def get_user_by_email(email):
    if mycursor is None:
        match = fallback_users[fallback_users['email'] == email]
        if match.empty:
            return None
        row = match.iloc[0]
        return {'name': row['name'], 'email': row['email'], 'password': row['password']}
    try:
        mycursor.execute("SELECT name,email,password FROM users WHERE email=%s", (email,))
        data = mycursor.fetchone()
        if data:
            return {'name': data[0], 'email': data[1], 'password': data[2]}
        # fallback check when user not found in DB
        match = fallback_users[fallback_users['email'] == email]
        if not match.empty:
            row = match.iloc[0]
            return {'name': row['name'], 'email': row['email'], 'password': row['password']}
        return None
    except Exception as err:
        print(f"Database error: {err}. Falling back to users.json.")
        match = fallback_users[fallback_users['email'] == email]
        if match.empty:
            return None
        row = match.iloc[0]
        return {'name': row['name'], 'email': row['email'], 'password': row['password']}


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/register', methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        c_password = request.form['c_password']
        if password != c_password:
            return render_template('register.html', message="Confirm password does not match!")

        user = get_user_by_email(email)
        if user is not None:
            return render_template('register.html', message="This email ID already exists!")

        query = "INSERT INTO users (name, email, password) VALUES (%s, %s, %s)"
        values = (name, email, password)
        executionquery(query, values)

        # validate write path by re-reading the user
        if get_user_by_email(email) is None:
            return render_template('register.html', message="Registration failed (DB/table unavailable). Try again or contact admin.")

        return render_template('login.html', message="Successfully Registered!")

    return render_template('register.html')


@app.route('/login', methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form['email']
        password = request.form['password']

        user = get_user_by_email(email)
        if user is None:
            return render_template('login.html', message="This email ID does not exist!")

        if password != user['password']:
            return render_template('login.html', message="Invalid Password!!")

        global user_email
        user_email = email
        return redirect("/home")

    return render_template('login.html')

@app.route('/home')
def home():
    return render_template('home.html')

# Load dataset
df = pd.read_csv('Dataset/synthetic_cotton_yield_data.csv')

# EDA Step: Label Encoding of categorical variables
label_encoder = LabelEncoder()

# List of categorical columns to encode
categorical_columns = [
    'Irrigation Method',
    'Cotton Type',
    'Farming Practice',
    'Pest Control Method',
    'Soil Type',
    'Harvesting Method'
]

# Apply label encoding
for column in categorical_columns:
    df[column] = label_encoder.fit_transform(df[column])

# Define features and target
X = df.drop('Cotton Yield', axis=1)  # Features
y = df['Cotton Yield']               # Target variable

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Initialize the RandomForestRegressor model
rf_model = RandomForestRegressor(random_state=42)

# Define hyperparameter grid for GridSearchCV
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [5, 10, 20],
    'min_samples_split': [2, 5, 10],
}

# Initialize GridSearchCV
grid_search = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid,
    cv=3,
    n_jobs=-1,
    scoring='neg_mean_squared_error'
)


#print(X_train.columns)

# Fit GridSearchCV to find the best model
grid_search.fit(X_train, y_train)

# Save the trained model for future use
model_path = os.path.join(app.root_path, 'Models', 'Random_Forest.joblib')
os.makedirs(os.path.dirname(model_path), exist_ok=True)
joblib.dump(grid_search.best_estimator_, model_path)

# Load your pre-trained image classification model if TensorFlow is available
IMAGE_MODEL_PATHS = [
    os.path.join(app.root_path, 'cotton_disease_model.h5'),
    os.path.join(app.root_path, 'Models', 'cotton_disease_model.h5'),
]
image_classification_model = None

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

def _find_image_model_path():
    for path in IMAGE_MODEL_PATHS:
        if os.path.exists(path):
            return path
    return None


def _load_image_classification_model():
    global image_classification_model
    if image_classification_model is not None:
        return True
    if load_model is None or not pil_available:
        return False
    loaded_path = _find_image_model_path()
    if not loaded_path:
        return False
    try:
        image_classification_model = load_model(loaded_path)
        print(f"Image classification model loaded from {loaded_path}")
        return True
    except Exception as err:
        print(f"Warning: Could not load image classification model from {loaded_path}: {err}")
        image_classification_model = None
        return False


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

if load_model is None or not pil_available:
    print("Warning: TensorFlow or Pillow unavailable; image classification disabled.")
    image_classification_model = None
else:
    # Try loading the model at startup, but still allow the app to start
    _load_image_classification_model()

# Define image class labels (adjust as per your classes)
class_labels = ['Diseased Cotton Leaf', 'Diseased Cotton Plant', 
                'Fresh Cotton Leaf','Fresh Cotton Plant']

# -------------------------- Route Definitions --------------------------

# Path to the trained Random Forest model
#model_path = 'Models/Random_Forest.joblib'

# Route for prediction
@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    """
    Route for predicting cotton yield based on input features.
    """
    if request.method == 'POST':
        # Collect input values from the form
        try:
            inp1 = int(request.form['inp1'])
            inp2 = int(request.form['inp2'])
            inp3 = int(request.form['inp3'])
            inp4 = int(request.form['inp4'])
            inp5 = int(request.form['inp5'])
            inp6 = float(request.form['inp6'])
            inp7 = float(request.form['inp7'])
            inp8 = float(request.form['inp8'])
            inp9 = float(request.form['inp9'])
            inp10 = float(request.form['inp10'])
            inp11 = int(request.form['inp11'])
            inp12 = float(request.form['inp12'])
            inp13 = float(request.form['inp13'])
        except ValueError:
            return render_template('prediction.html', error="Please ensure all fields are filled correctly with numbers.")

        # Ensure all input values are present
        input_features = [
            float(inp1), float(inp2), float(inp3), float(inp4),
            float(inp5), inp6, inp7, inp8, inp9, inp10, inp11, inp12, inp13
        ]
        
        # Prepare the input data for prediction
        input_data = np.array([input_features])

        # Check if model exists, and load it
        if os.path.exists(model_path):
            rf_model = joblib.load(model_path)
        else:
            return render_template('prediction.html', error="Model not found. Please check the model path.")

        # Perform prediction
        prediction = rf_model.predict(input_data)

        # Render the prediction result
        return render_template('prediction.html', prediction=round(prediction[0], 2))

    return render_template('prediction.html')


# app.config['UPLOAD_FOLDER'] is already configured above


@app.route('/classification', methods=['GET', 'POST'])
def classification():
    """
    Route for image classification.
    """
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('classification.html', error="No file part in the request.")
        
        file = request.files['file']
        
        if file.filename == '':
            return render_template('classification.html', error="No file selected for uploading.")

        filename = secure_filename(file.filename)
        if filename == '':
            return render_template('classification.html', error="Invalid file name.")

        if not allowed_file(filename):
            return render_template('classification.html', error="Unsupported file type. Use PNG, JPG, JPEG, or GIF.")

        # Save the uploaded image to the server
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(file_path)
        print(f"File saved to: {file_path}")  # Debugging line

        if not _load_image_classification_model():
                model_hint = (
                    "Image classification model unavailable. "
                    "Place 'cotton_disease_model.h5' in the app root or Models/ folder."
                )
                return render_template(
                    'classification.html',
                    error=model_hint,
                    file_path=filename,
                    prediction=False
                )
        # Preprocess the image for classification using Pillow
        if not pil_available:
            return render_template('classification.html', error="Pillow is not installed in the running Python environment. Install pillow and restart the app.", file_path=filename)
        try:
            img = Image.open(file_path).convert('RGB')
            img = img.resize((224, 224))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
        except Exception as err:
            print(f"Error preprocessing image: {err}")
            return render_template('classification.html', error=f"Could not preprocess image: {err}", file_path=filename)

        # Perform prediction using the image classification model
        try:
            prediction = image_classification_model.predict(img_array)
            print(f"Prediction: {prediction}")  # Debugging line
        except Exception as err:
            print(f"Error during image model prediction: {err}")
            return render_template('classification.html', error=f"Image model inference failed: {err}. Ensure the model expects a single input tensor with shape (224,224,3), or retrain a compliant model.", file_path=filename)
        
        # Get the predicted class index
        try:
            class_index = np.argmax(prediction, axis=1)[0]
        except Exception as err:
            print(f"Error getting class index: {err}")
            return render_template('classification.html', error=f"Unexpected prediction output shape: {err}. Received prediction={prediction}.", file_path=filename)

        image_prediction = class_labels[class_index]  # Get the corresponding class label
        
        # Render the classification result
        return render_template(
            'classification.html',
            image_prediction=image_prediction,
            file_path=filename,
            prediction=True
        )

    return render_template('classification.html')

# -------------------------- Run the App --------------------------

if __name__ == "__main__":
    app.run(debug=True)
