from flask import Flask,render_template,request
import joblib
import numpy as np

model=joblib.load('model.pkl')

app = Flask(__name__)
# empty app created

@app.route('/')
# end point created
def index():

    return render_template('patient_details.html')

@app.route('/getresults',methods=['POST'])
def getresults():

    result=request.form 
    
    print(result)

    name = result.get('name', '')
    sex=float(result['sex'])
    age=float(result['age'])
    cp=float(result['cp'])
    trestbps=float(result['trestbps'])
    chol=float(result['chol'])
    fbs=float(result['fbs'])
    restecg=float(result['restecg'])
    thalach=float(result['thalach'])
    exang=float(result['exang'])
    oldpeak=float(result['oldpeak'])
    slope=float(result['slope'])
    ca=float(result['ca'])
    thal=float(result['thal'])

    features = np.array([sex, age, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]).reshape(1,-1)

    prediction = model.predict(features)

    if prediction[0] == 1:
        text = "High Risk"
    else:
        text = "Low Risk"
    return render_template('test-1.html', name=name, result=text)

# if__name__ == '__main__':
app.run(debug=True) 
# run the website
