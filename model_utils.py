# from asyncio.log import logger
# import os
# import uuid
# from pdf2image import convert_from_path
# from PIL import Image
# from ultralytics import YOLO
# import fiona
# from shapely.geometry import LineString, Polygon, mapping
# from shapely.geometry import box as shapely_box
# from shapely.ops import unary_union
# import numpy as np
# from fiona.crs import from_epsg
# import zipfile

# # Paths
# POPPLER_PATH = r"E:\PRINT_SHIDA\poppler\poppler-23.11.0\Library\bin"
# MODEL_PATH = r"E:\ARCHFIX_PRJ\15_07_2025\train\content\runs\segment\train\weights\best.pt"
# OUTPUT_IMAGE_DIR = "static/output"
# SHP_DIR = "output_shp"

# # Model and dirs
# model = YOLO(MODEL_PATH)
# os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)
# os.makedirs(SHP_DIR, exist_ok=True)

# # Constants
# WALL_CLASS_ID = 3
# WALL_WIDTH = 20  # pixels
# EXTENSION_LENGTH = 300


# def convert_pdf_to_images(pdf_path):
#     Image.MAX_IMAGE_PIXELS = None
#     images = convert_from_path(pdf_path, dpi=300, poppler_path=POPPLER_PATH)
#     image_paths = []
#     for i, img in enumerate(images):
#         path = os.path.join(OUTPUT_IMAGE_DIR, f"{uuid.uuid4()}_page_{i+1}.jpg")
#         img.save(path, "JPEG")
#         image_paths.append(path)
#     return image_paths


# def convert_image_directly(image_path):
#     return [image_path]


# def is_horizontal(box):
#     return abs(box[2] - box[0]) > abs(box[3] - box[1])


# def get_centerline(box):
#     x1, y1, x2, y2 = box
#     if is_horizontal(box):
#         y = (y1 + y2) / 2
#         return LineString([(x1, y), (x2, y)])
#     else:
#         x = (x1 + x2) / 2
#         return LineString([(x, y1), (x, y2)])


# def extend_line(line, lines, max_extend=EXTENSION_LENGTH):
#     coords = list(line.coords)
#     p1, p2 = coords[0], coords[1]
#     vec = np.array(p2) - np.array(p1)
#     vec = vec / np.linalg.norm(vec)

#     def try_extend(pt, direction):
#         for i in range(10, max_extend, 10):
#             new_pt = np.array(pt) + direction * i
#             extended = LineString([pt, new_pt])
#             hits = [l for l in lines if l != line and extended.intersects(l)]
#             if len(hits) >= 1:
#                 return new_pt
#         return new_pt

#     new_p1 = try_extend(p1, -vec)
#     new_p2 = try_extend(p2, vec)
#     return LineString([tuple(new_p1), tuple(new_p2)])


# def line_to_polygon(line, width=WALL_WIDTH):
#     return line.buffer(width / 2, cap_style=2)


# def predict_and_save_shapefile(image_paths, shp_output_path):
#     schema = {
#         'geometry': 'Polygon',
#         'properties': {
#             'class_id': 'int',
#             'confidence': 'float',
#             'image_name': 'str',
#             'original_width': 'int',
#             'original_height': 'int'
#         }
#     }

#     with fiona.open(shp_output_path, mode='w', driver='ESRI Shapefile', schema=schema) as shp:
#         for img_path in image_paths:
#             # Get actual image dimensions
#             from PIL import Image
#             with Image.open(img_path) as img:
#                 img_width, img_height = img.size
            
#             result = model(img_path)[0]
#             boxes = result.boxes.xyxy.cpu().numpy()
#             classes = result.boxes.cls.cpu().numpy()
#             scores = result.boxes.conf.cpu().numpy()
#             image_name = os.path.basename(img_path)

#             wall_lines = []
#             wall_info = []

#             for box, cls, conf in zip(boxes, classes, scores):
#                 if int(cls) == WALL_CLASS_ID:
#                     line = get_centerline(box)
#                     wall_lines.append(line)
#                     wall_info.append((line, conf))

#             # Process each wall
#             for line, conf in wall_info:
#                 extended = extend_line(line, wall_lines)
#                 poly = line_to_polygon(extended)
                
#                 # Store with original image dimensions as reference
#                 shp.write({
#                     'geometry': mapping(poly),
#                     'properties': {
#                         'class_id': WALL_CLASS_ID,
#                         'confidence': float(conf),
#                         'image_name': image_name,
#                         'original_width': img_width,
#                         'original_height': img_height
#                     }
#                 })

# def shapefile_to_geojson(shp_path):
#     """Convert shapefile to GeoJSON for web display"""
#     try:
#         import fiona
        
#         geojson_features = []
        
#         with fiona.open(shp_path) as src:
#             for feature in src:
#                 # Coordinates are already in pixel space, no transformation needed
#                 geojson_features.append({
#                     "type": "Feature",
#                     "geometry": feature["geometry"],
#                     "properties": feature["properties"]
#                 })
        
#         return {
#             "type": "FeatureCollection",
#             "features": geojson_features
#         }
#     except Exception as e:
#         logger.error(f"Failed to convert shapefile to GeoJSON: {e}")
#         return None
    
# def zip_shapefile(shp_path):
#     base = os.path.splitext(shp_path)[0]
#     zip_path = base + ".zip"
#     with zipfile.ZipFile(zip_path, 'w') as zipf:
#         for ext in ['.shp', '.shx', '.dbf', '.prj', '.cpg']:
#             file = base + ext
#             if os.path.exists(file):
#                 zipf.write(file, arcname=os.path.basename(file))
#     return zip_path

from asyncio.log import logger
import os
import uuid
from pdf2image import convert_from_path
from PIL import Image
from ultralytics import YOLO
import fiona
from shapely.geometry import LineString, Polygon, mapping, box as shapely_box
from shapely.ops import unary_union
import numpy as np
from fiona.crs import from_epsg
import zipfile

# Paths
POPPLER_PATH = r"E:\PRINT_SHIDA\poppler\poppler-23.11.0\Library\bin"
MODEL_PATH = r"E:\ARCHFIX_PRJ\15_07_2025\train\content\runs\segment\train\weights\best.pt"
OUTPUT_IMAGE_DIR = "static/output"
SHP_DIR = "output_shp"

# Model and dirs
model = YOLO(MODEL_PATH)
os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)
os.makedirs(SHP_DIR, exist_ok=True)

# Class definitions - adjust these based on your actual model classes
CLASS_NAMES = {
    0: 'door',
    1: 'window', 
    2: 'room',
    3: 'wall',
    4: 'stairs',
    5: 'column',
    6: 'furniture',
    7: 'bathroom',
    8: 'kitchen',
    9: 'elevator'
}

# Processing parameters for specific classes
WALL_CLASS_ID = 3
WALL_WIDTH = 20  # pixels
EXTENSION_LENGTH = 300


def convert_pdf_to_images(pdf_path):
    Image.MAX_IMAGE_PIXELS = None
    images = convert_from_path(pdf_path, dpi=300, poppler_path=POPPLER_PATH)
    image_paths = []
    for i, img in enumerate(images):
        path = os.path.join(OUTPUT_IMAGE_DIR, f"{uuid.uuid4()}_page_{i+1}.jpg")
        img.save(path, "JPEG")
        image_paths.append(path)
    return image_paths


def convert_image_directly(image_path):
    return [image_path]


def is_horizontal(box):
    return abs(box[2] - box[0]) > abs(box[3] - box[1])


def get_centerline(box):
    x1, y1, x2, y2 = box
    if is_horizontal(box):
        y = (y1 + y2) / 2
        return LineString([(x1, y), (x2, y)])
    else:
        x = (x1 + x2) / 2
        return LineString([(x, y1), (x, y2)])


def extend_line(line, lines, max_extend=EXTENSION_LENGTH):
    coords = list(line.coords)
    p1, p2 = coords[0], coords[1]
    vec = np.array(p2) - np.array(p1)
    vec = vec / np.linalg.norm(vec)

    def try_extend(pt, direction):
        for i in range(10, max_extend, 10):
            new_pt = np.array(pt) + direction * i
            extended = LineString([pt, new_pt])
            hits = [l for l in lines if l != line and extended.intersects(l)]
            if len(hits) >= 1:
                return new_pt
        return new_pt

    new_p1 = try_extend(p1, -vec)
    new_p2 = try_extend(p2, vec)
    return LineString([tuple(new_p1), tuple(new_p2)])


def line_to_polygon(line, width=WALL_WIDTH):
    return line.buffer(width / 2, cap_style=2)


def box_to_polygon(box):
    """Convert a bounding box to a polygon"""
    x1, y1, x2, y2 = box
    return Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)])


def mask_to_polygon(mask_points):
    """Convert mask points to a polygon if available"""
    if mask_points is not None and len(mask_points) > 2:
        try:
            # Ensure the polygon is closed
            points = list(mask_points)
            if points[0] != points[-1]:
                points.append(points[0])
            return Polygon(points)
        except:
            return None
    return None


def predict_and_save_shapefile(image_paths, shp_output_path):
    schema = {
        'geometry': 'Polygon',
        'properties': {
            'class_id': 'int',
            'class_name': 'str',
            'confidence': 'float',
            'image_name': 'str',
            'original_width': 'int',
            'original_height': 'int'
        }
    }

    with fiona.open(shp_output_path, mode='w', driver='ESRI Shapefile', schema=schema) as shp:
        for img_path in image_paths:
            # Get actual image dimensions
            with Image.open(img_path) as img:
                img_width, img_height = img.size
            
            result = model(img_path)[0]
            boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
            classes = result.boxes.cls.cpu().numpy() if result.boxes is not None else []
            scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else []
            
            # Check if we have segmentation masks
            masks = None
            if hasattr(result, 'masks') and result.masks is not None:
                masks = result.masks.xy  # This gives us the polygon coordinates
            
            image_name = os.path.basename(img_path)

            # Process walls specially (with extension logic)
            wall_lines = []
            wall_info = []
            
            # Process all detections
            for idx, (box, cls, conf) in enumerate(zip(boxes, classes, scores)):
                class_id = int(cls)
                class_name = CLASS_NAMES.get(class_id, f'class_{class_id}')
                
                # Special processing for walls
                if class_id == WALL_CLASS_ID:
                    line = get_centerline(box)
                    wall_lines.append(line)
                    wall_info.append((line, conf, class_id, class_name))
                else:
                    # For non-wall classes, use mask if available, otherwise use bbox
                    if masks is not None and idx < len(masks):
                        poly = mask_to_polygon(masks[idx])
                    else:
                        poly = box_to_polygon(box)
                    
                    if poly is not None and poly.is_valid:
                        shp.write({
                            'geometry': mapping(poly),
                            'properties': {
                                'class_id': class_id,
                                'class_name': class_name,
                                'confidence': float(conf),
                                'image_name': image_name,
                                'original_width': img_width,
                                'original_height': img_height
                            }
                        })

            # Process walls with extension
            for line, conf, class_id, class_name in wall_info:
                extended = extend_line(line, wall_lines)
                poly = line_to_polygon(extended)
                
                if poly is not None and poly.is_valid:
                    shp.write({
                        'geometry': mapping(poly),
                        'properties': {
                            'class_id': class_id,
                            'class_name': class_name,
                            'confidence': float(conf),
                            'image_name': image_name,
                            'original_width': img_width,
                            'original_height': img_height
                        }
                    })
            
            logger.info(f"Processed {len(boxes)} detections from {image_name}")


def shapefile_to_geojson(shp_path):
    """Convert shapefile to GeoJSON for web display"""
    try:
        import fiona
        
        geojson_features = []
        
        with fiona.open(shp_path) as src:
            for feature in src:
                # Coordinates are already in pixel space, no transformation needed
                geojson_features.append({
                    "type": "Feature",
                    "geometry": feature["geometry"],
                    "properties": feature["properties"]
                })
        
        return {
            "type": "FeatureCollection",
            "features": geojson_features
        }
    except Exception as e:
        logger.error(f"Failed to convert shapefile to GeoJSON: {e}")
        return None
    

def zip_shapefile(shp_path):
    base = os.path.splitext(shp_path)[0]
    zip_path = base + ".zip"
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for ext in ['.shp', '.shx', '.dbf', '.prj', '.cpg']:
            file = base + ext
            if os.path.exists(file):
                zipf.write(file, arcname=os.path.basename(file))
    return zip_path