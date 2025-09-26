import os
import webbrowser
from flask import Flask, render_template, request, redirect, url_for, flash
import torch
from utils import load_model, preprocess_image, create_prototype, predict_class

app = Flask(__name__)
app.secret_key = "supersecretkey"
app.config["UPLOAD_FOLDER"] = "static/uploads/"
app.config["ALLOWED_EXTENSIONS"] = {"png", "jpg", "jpeg"}

# Load the best model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model("best_model.pth", device)

# Dictionary to store class prototypes
class_prototypes = {}

# Ensure upload folder exists
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "train" in request.form:
            # Handle training (creating prototypes)
            class_name = request.form["class_name"]
            files = request.files.getlist("train_images")

            if not class_name:
                flash("Please provide a class name.", "error")
                return redirect(url_for("index"))

            if len(files) < 1:
                flash("Please upload at least one image.", "error")
                return redirect(url_for("index"))

            # Preprocess and store images
            images = []
            for file in files:
                if file and allowed_file(file.filename):
                    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
                    file.save(filepath)
                    image = preprocess_image(filepath, device)
                    images.append(image)

            # Create class prototype
            prototype = create_prototype(model, images)
            class_prototypes[class_name] = prototype
            flash(f"Class '{class_name}' prototype created successfully!", "success")

        elif "test" in request.form:
            # Handle testing (prediction)
            file = request.files["test_image"]
            if file and allowed_file(file.filename):
                filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
                file.save(filepath)
                test_image = preprocess_image(filepath, device)

                # Predict class
                predicted_class = predict_class(model, test_image, class_prototypes)
                flash(f"Predicted Class: {predicted_class}", "info")
            else:
                flash("Please upload a valid image for testing.", "error")

    return render_template("index.html")

if __name__ == "__main__":
    # Open the web page automatically
    webbrowser.open("http://127.0.0.1:5000/")
    app.run(debug=True)