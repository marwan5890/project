from flask import Flask , render_template,request
app = Flask(__name__)
from transformers import pipeline
import pickle

summarizer = pipeline("summarization" , model="t5-small" , tokenizer="t5-small")

def summarize_article(text) :
    text = "summarize: " + text
    summary =summarizer(text , max_length=150 , do_sample=False)
    return summary[0]["summary_text"]


@app.route('/')
def home():
    return render_template("index.html")

@app.route('/summary',methods=["GET","POST"])
def summary():
    summary = None
    if request.method == "POST" :
        article = request.form["aricle"]
        if len(article.split()) > 30 :
            summary = summarize_article(article)
        else :
            summary= "Your Text is small"

    return render_template("summary.html",summary=summary)

model = pickle.load(open("heart_risk_model.pkl", "rb"))

def predict_heart_risk(data) :
    # [0,0,0,1,1,1,1,0,0,0,12,0]
    risk = model.predict([data])[0]

    return "High Risk Detected!!" if risk ==1 else "NO Risk"


@app.route('/life',methods=["GET","POST"]) 
def life() : 
    result = None 
    if request.method == "POST" :
        data = [float(request.form.get(col))for col in [
            "Chest_Pain","Shortness_of_Breath","Fatigue","Palpitations","Dizziness","Swelling","Pain_Arms_Jaw_Back",
            "Cold_Sweats_Nausea","High_BP","High_Cholesterol","Diabetes","Smoking","Obesity","Sedentary_Lifestyle",
            "Family_History","Chronic_Stress", "Gender" , "Age"]]
        result = predict_heart_risk(data)
    return render_template("lifeStyle.html", result=result)

app.run()