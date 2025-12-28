from flask import Flask, render_template, request
from transformers import pipeline
import pickle

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/diseases")
def diseases():
    return render_template("diseases.html")

@app.route("/tips")
def tips():
    return render_template("tips.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/body_human")
def body_human():
    return render_template("body_human.html")

@app.route("/body_human/brain")
def brain():
    return render_template("diseases/brain.html")

@app.route("/body_human/chest")
def chest():
    return render_template("diseases/chest.html")


@app.route("/body_human/heart")
def heart():
    return render_template("diseases/heart.html")


@app.route("/body_human/kidney.html")
def kidney():
    return render_template("diseases/kidney.html")


@app.route("/body_human/liver_disease")
def liver_disease():
    return render_template("diseases/liver_disease.html")


@app.route("/body_human/stomach_disease")
def stomach_disease():
    return render_template("diseases/stomach_disease.html")

@app.route("/heart failture")
def heart1_failture():
    return render_template("heart failture.html")

@app.route("/asthma")
def asthma():
    return render_template("asthma.html")

@app.route("/kidney failture")
def kidney1_failture():
    return render_template("kidney failture.html")

@app.route("/seliac")
def seliac():
    return render_template("seliac.html")

@app.route("/anemia")
def anemia():
    return render_template("anemia.html")

@app.route("/corona")
def corona():
    return render_template("corona.html")

@app.route("/arthritis")
def arthritis():
    return render_template("arthritis.html")

@app.route("/crohn")
def crohn():
    return render_template("crohn.html")

@app.route("/cancer")
def cancer():
    return render_template("cancer.html")

@app.route("/doctors")
def doctors():
    return render_template("doctors.html")

@app.route("/heart_d")
def heart_d():
    return render_template("heart_d.html")

@app.route("/kidneys_d")
def kidneys_d():
    return render_template("kidneys_d.html")

@app.route("/diabetes_d")
def Diabetes_d():
    return render_template("diabetes_d.html")

@app.route("/Obesity_d")
def Obesity_d():
    return render_template("Obesity_d.html")

@app.route("/Anemia_d")
def Anemia_d():
    return render_template("Anemia_d.html")

@app.route("/Stomach_d")
def Stomach_d():
    return render_template("Stomach_d.html")

@app.route("/Liver_d")
def Liver_d():
    return render_template("Liver_d.html")

@app.route("/body_human/brain/Stroke")
def Stroke2():
    return render_template("Stroke2.html")

@app.route("/body_human/brain/Epilepsy")
def Epilepsy2():
    return render_template("Epilepsy2.html")

@app.route("/body_human/chest/asthma")
def asthma2():
    return render_template("asthma2.html")

@app.route("/body_human/chest/pneumonia")
def pneumonia2():
    return render_template("Pneumonia2.html")

@app.route("/body_human/heart/heart failure")
def Heart_Failure2():
    return render_template("Heart_Failure2.html")

@app.route("/body_human/heart/heart valves")
def Heart_valves2():
    return render_template("Heart_valves2.html")

@app.route("/body_human/kidney/kidney failture")
def kidney_failture2():
    return render_template("kidney_failture2.html")

@app.route("/body_human/kidney/kidney stones")
def kidney_stones2():
    return render_template("kidney_stones2.html")

@app.route("/body_human/Liver_disease/Viral_Hepatitis")
def Viral_Hepatitis2():
    return render_template("Viral_Hepatitis2.html")

@app.route("/body_human/Liver_disease/fatty_liver")
def fatty_liver2():
    return render_template("fatty_liver2.html")

@app.route("/body_human/stomach_disease/gastritis")
def gastritis2():
    return render_template("gastritis2.html")

@app.route("/body_human/stomach_disease/reflux")
def reflux2():
    return render_template("reflux2.html")





summarizer = pipeline("summarization" , model="t5-small" , tokenizer="t5-small")

def summarize_article(text) :
    text = "summarize: " + text
    summary =summarizer(text , max_length=150 , do_sample=False)
    return summary[0]["summary_text"]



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


@app.route('/lifeStyle',methods=["GET","POST"]) 
def lifestyle() : 
    result = None 
    if request.method == "POST" :
        data = [float(request.form.get(col))for col in [
            "Chest_Pain","Shortness_of_Breath","Fatigue","Palpitations","Dizziness","Swelling","Pain_Arms_Jaw_Back",
            "Cold_Sweats_Nausea","High_BP","High_Cholesterol","Diabetes","Smoking","Obesity","Sedentary_Lifestyle",
            "Family_History","Chronic_Stress", "Gender" , "Age"]]
        result = predict_heart_risk(data)
    return render_template("lifeStyle.html", result=result)

app.run()















