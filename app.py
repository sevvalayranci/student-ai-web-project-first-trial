from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

base_dir = os.path.dirname(__file__)
model_path = os.path.join(base_dir, "student_model.pkl")

model = joblib.load(model_path)

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""

    if request.method == "POST":
        try:
            math = float(request.form["math"])
            physics = float(request.form["physics"])
            chemistry = float(request.form["chemistry"])

            student_data = [[math, physics, chemistry]]

            prediction = model.predict(student_data)

            if prediction[0] == 1:
                result = "Öğrenci GEÇTİ ✅"
            else:
                result = "Öğrenci KALDI ❌"

        except:
            result = "Bir hata oluştu."

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)