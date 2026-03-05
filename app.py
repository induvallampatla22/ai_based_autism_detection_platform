from flask import Flask, render_template, request
import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import json
import requests
from models.autism_models import AutismCNN

app = Flask(__name__)

device = torch.device("cpu")

model = AutismCNN().to(device)
model.load_state_dict(torch.load("cnn_autism_model.pth", map_location=device))
model.eval()

transform = transforms.Compose([
transforms.Resize((64,64)),
transforms.ToTensor()
])

os.makedirs("uploads", exist_ok=True)

# -------------------------
# Hospital Finder
# -------------------------

def get_nearby_hospitals(city):

    try:

        headers = {
            "User-Agent": "autism-ai-app"
        }

        # Get city coordinates
        url = "https://nominatim.openstreetmap.org/search"

        params = {
            "q": city,
            "format": "json"
        }

        location = requests.get(url, params=params, headers=headers).json()

        if not location:
            return []

        lat = location[0]["lat"]
        lon = location[0]["lon"]

        # Overpass API
        overpass_url = "https://overpass-api.de/api/interpreter"

        query = f"""
        [out:json];
        node
        ["amenity"="hospital"]
        (around:5000,{lat},{lon});
        out;
        """

        response = requests.post(overpass_url, data=query, headers=headers)

        data = response.json()

        hospitals = []

        for place in data.get("elements", [])[:5]:

            name = place.get("tags", {}).get("name", "Hospital")

            hospitals.append({
                "name": name,
                "lat": place.get("lat"),
                "lon": place.get("lon")
            })

        return hospitals

    except Exception as e:
        print("Hospital API error:", e)
        return []

# -------------------------
# Routes
# -------------------------

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/screening")
def screening():
    return render_template("screening.html")

@app.route("/predict",methods=["POST"])
def predict():

    eye=float(request.form["eye"])
    name=float(request.form["name"])
    social=float(request.form["social"])
    speech=float(request.form["speech"])
    repeat=float(request.form["repeat"])
    city=request.form["city"]

    behavioral_score=(eye+name+social+speech+repeat)/25

    face_score=0

    image=request.files["image"]

    if image and image.filename!="":

        path=os.path.join("uploads",image.filename)
        image.save(path)

        img=Image.open(path).convert("RGB")
        img=transform(img).unsqueeze(0)

        with torch.no_grad():

            output=model(img)

            face_score=torch.sigmoid(output).item()

    final_score=(behavioral_score+face_score)/2

    percent=round(final_score*100,2)

    if final_score<0.3:
        risk="Low Autism Risk"
        color="green"

    elif final_score<0.6:
        risk="Moderate Autism Risk"
        color="orange"

    else:
        risk="High Autism Risk"
        color="red"

    hospitals=get_nearby_hospitals(city)

    therapy=[
    "Speech Therapy",
    "Behavior Therapy",
    "Communication Therapy",
    "Occupational Therapy"
    ]

    food=[
    "Milk",
    "Eggs",
    "Fish",
    "Fruits",
    "Vegetables"
    ]

    return render_template(
    "result.html",
    risk=risk,
    score=percent,
    color=color,
    hospitals=hospitals,
    therapy=therapy,
    food=food
    )

if __name__=="__main__":
    app.run(debug=True)