import os
import uuid
from pdf2image import convert_from_path
from ultralytics import YOLO
import fiona
from shapely.geometry import box, mapping
from fiona.crs import from_epsg
import zipfile

POPPLER_PATH = r"E:\PRINT_SHIDA\poppler\poppler-23.11.0\Library\bin"
MODEL_PATH = r"E:\ARCHFIX_PRJ\15_07_2025\train\content\runs\segment\train\weights\best.pt"
OUTPUT_IMAGE_DIR = "static/output"
SHP_DIR = "output_shp"
from PIL import Image

model = YOLO(MODEL_PATH)
os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)
os.makedirs(SHP_DIR, exist_ok=True)


def convert_pdf_to_images(pdf_path):
    Image.MAX_IMAGE_PIXELS = None  # Disable decompression bomb limit
    images = convert_from_path(pdf_path, dpi=500, poppler_path=POPPLER_PATH)
    image_paths = []
    for i, img in enumerate(images):
        path = os.path.join(OUTPUT_IMAGE_DIR, f"{uuid.uuid4()}_page_{i+1}.jpg")
        img.save(path, "JPEG")
        image_paths.append(path)
    return image_paths

def predict_and_save_shapefile(image_paths, shp_output_path):
    schema = {
        'geometry': 'Polygon',
        'properties': {
            'class_id': 'int',
            'confidence': 'float',
            'image_name': 'str'
        }
    }

    with fiona.open(shp_output_path, mode='w', driver='ESRI Shapefile', crs=from_epsg(3857), schema=schema) as shp:
        for img_path in image_paths:
            result = model(img_path)[0]
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()

            image_name = os.path.basename(img_path)

            for box, cls, conf in zip(boxes, classes, scores):
                x1, y1, x2, y2 = box
                geom = box_geom(x1, y1, x2, y2)
                shp.write({
                    'geometry': mapping(geom),
                    'properties': {
                        'class_id': int(cls),
                        'confidence': float(conf),
                        'image_name': image_name
                    }
                })


def box_geom(x1, y1, x2, y2):
    # Flip Y axis for shapefile if needed
    return box(x1, y1, x2, y2)


def zip_shapefile(shp_path):
    base = os.path.splitext(shp_path)[0]
    zip_path = base + ".zip"
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for ext in ['.shp', '.shx', '.dbf', '.prj', '.cpg']:
            file = base + ext
            if os.path.exists(file):
                zipf.write(file, arcname=os.path.basename(file))
    return zip_path
