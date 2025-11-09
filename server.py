from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq

app = FastAPI()

model_id = "Salesforce/blip-image-captioning-base"  # usa base, no large (Render free = sin GPU)
device = "cpu"

print("Cargando modelo...")
model = AutoModelForVision2Seq.from_pretrained(model_id)
processor = AutoProcessor.from_pretrained(model_id)
print("Modelo cargado exitosamente.")

@app.get("/")
def root():
    return {"status": "ok", "message": "BLIP Caption API is running"}

@app.post("/caption")
async def caption_image(file: UploadFile = File(...)):
    try:
        image = Image.open(file.file).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        out = model.generate(**inputs)
        caption = processor.decode(out[0], skip_special_tokens=True)
        return {"caption": caption}
    except Exception as e:
        return {"error": str(e)}
