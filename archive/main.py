from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
import uuid, os, shutil

from model_utils import convert_pdf_to_images, predict_and_save_shapefile, zip_shapefile, SHP_DIR

app = FastAPI()

@app.post("/predict-to-shp")
async def predict_to_shapefile(file: UploadFile = File(...)):
    temp_pdf = f"temp_{uuid.uuid4()}.pdf"
    with open(temp_pdf, "wb") as f:
        shutil.copyfileobj(file.file, f)

    image_paths = convert_pdf_to_images(temp_pdf)

    # SHP output path
    shp_base = os.path.join(SHP_DIR, f"pred_{uuid.uuid4()}")
    shp_path = shp_base + ".shp"

    # Predict and save SHP
    predict_and_save_shapefile(image_paths, shp_path)
    zip_path = zip_shapefile(shp_path)

    # Cleanup temp
    os.remove(temp_pdf)

    return FileResponse(zip_path, filename=os.path.basename(zip_path), media_type='application/zip')
