from flask import Flask, render_template,request
import cv2
import numpy as np
from keras.models import load_model
from keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)
model = load_model('mask_detector_mobilenetv2.h5')


@app.route('/',methods =['GET','POST'])
def index():
    result = None
    if request.method == 'POST':
        file = request.files['image']
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = preprocess_input(img)
        img = img.reshape(1, 224, 224, 3)

        prediction = model.predict(img)[0][0]
        result = "Mask Detected" if prediction < 0.5 else "No Mask Detected"

    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(host="0.0.0.0",port =5000)