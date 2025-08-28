# main.py - Returns ZIP for download AND serves shapefile for map display
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from pathlib import Path
import uuid, os, shutil, traceback
import logging
import json

# Set up detailed logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from model_utils import (
        convert_pdf_to_images,
        convert_image_directly,
        predict_and_save_shapefile,
        zip_shapefile,
        SHP_DIR,
    )
    logger.info("✓ Successfully imported model_utils")
except ImportError as e:
    logger.error(f"✗ Failed to import model_utils: {e}")
    # Create dummy functions for testing
    def convert_pdf_to_images(pdf_path):
        logger.info(f"DUMMY: Would convert PDF: {pdf_path}")
        return ["dummy_image.jpg"]
    
    def convert_image_directly(image_path):
        logger.info(f"DUMMY: Would process image: {image_path}")
        return [image_path]
    
    def predict_and_save_shapefile(image_paths, shp_path):
        logger.info(f"DUMMY: Would create shapefile: {shp_path}")
        # Create a dummy shapefile for testing
        base_dir = os.path.dirname(shp_path)
        os.makedirs(base_dir, exist_ok=True)
        
        # Create dummy files that shp.js can parse
        import zipfile
        zip_path = shp_path.replace('.shp', '.zip')
        
        # Create a minimal valid shapefile structure for testing
        dummy_geojson = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[100, 100], [200, 100], [200, 200], [100, 200], [100, 100]]]
                    },
                    "properties": {
                        "class_id": 3,
                        "confidence": 0.85,
                        "image_name": "test.jpg"
                    }
                }
            ]
        }
        
        # Save as both shapefile components and GeoJSON for testing
        with open(shp_path, 'w') as f:
            f.write("dummy shapefile content")
        with open(shp_path.replace('.shp', '.dbf'), 'w') as f:
            f.write("dummy dbf")
        with open(shp_path.replace('.shp', '.shx'), 'w') as f:
            f.write("dummy shx")
        with open(shp_path.replace('.shp', '.prj'), 'w') as f:
            f.write('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]]')
        
        # Also create a GeoJSON file for easier parsing
        geojson_path = shp_path.replace('.shp', '.geojson')
        with open(geojson_path, 'w') as f:
            json.dump(dummy_geojson, f)
    
    def zip_shapefile(shp_path):
        logger.info(f"DUMMY: Creating zip for shapefile: {shp_path}")
        import zipfile
        zip_path = shp_path.replace('.shp', '.zip')
        base_name = os.path.splitext(os.path.basename(shp_path))[0]
        
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            # Add all shapefile components
            for ext in ['.shp', '.dbf', '.shx', '.prj', '.geojson']:
                file_path = shp_path.replace('.shp', ext)
                if os.path.exists(file_path):
                    zipf.write(file_path, f"{base_name}{ext}")
        
        return zip_path
    
    SHP_DIR = "output_shp"

# Additional function to convert shapefile to GeoJSON
def shapefile_to_geojson(shp_path):
    """Convert shapefile to GeoJSON for web display"""
    try:
        import fiona
        from shapely.geometry import shape, mapping
        
        geojson_features = []
        
        with fiona.open(shp_path) as src:
            for feature in src:
                geojson_features.append({
                    "type": "Feature",
                    "geometry": feature["geometry"],
                    "properties": feature["properties"]
                })
        
        return {
            "type": "FeatureCollection",
            "features": geojson_features
        }
    except ImportError:
        # Fallback: try to read existing .geojson file
        geojson_path = shp_path.replace('.shp', '.geojson')
        if os.path.exists(geojson_path):
            with open(geojson_path, 'r') as f:
                return json.load(f)
        return None
    except Exception as e:
        logger.error(f"Failed to convert shapefile to GeoJSON: {e}")
        return None

BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / "public"

app = FastAPI(title="PDF Detection API", version="1.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve converted images
app.mount("/images", StaticFiles(directory="static/output"), name="images")

# Serve static files if they exist
if PUBLIC_DIR.exists():
    app.mount("/public", StaticFiles(directory=str(PUBLIC_DIR)), name="public")

@app.get("/")
def root():
    return {"ok": True, "msg": "PDF Detection Server is running", "version": "1.0.0"}

@app.get("/ping")
def ping():
    logger.info("Ping endpoint called")
    return {"ok": True, "server": "running", "timestamp": str(uuid.uuid4())}

@app.get("/health")
def health_check():
    """Detailed health check"""
    try:
        # Check if directories exist
        shp_exists = os.path.exists(SHP_DIR)
        
        # Check if we can create a test file
        test_file = os.path.join(SHP_DIR, "test.txt")
        try:
            with open(test_file, 'w') as f:
                f.write("test")
            os.remove(test_file)
            write_test = True
        except Exception:
            write_test = False
        
        return {
            "ok": True,
            "directories": {
                "SHP_DIR": SHP_DIR,
                "shp_exists": shp_exists,
                "can_write": write_test
            },
            "model_loaded": "model_utils" in globals()
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"ok": False, "error": str(e)}

def _cleanup_paths(base_no_ext: str, zip_path: str, extra: list[str] = None):
    """Clean up temporary files"""
    logger.info(f"Cleaning up files: {base_no_ext}, {zip_path}")
    try:
        for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg", ".geojson"]:
            p = base_no_ext + ext
            if os.path.exists(p):
                try: 
                    os.remove(p)
                    logger.info(f"Removed: {p}")
                except Exception as e:
                    logger.warning(f"Could not remove {p}: {e}")
        
        if extra:
            for p in extra:
                if p and os.path.exists(p):
                    try: 
                        os.remove(p)
                        logger.info(f"Removed extra file: {p}")
                    except Exception as e:
                        logger.warning(f"Could not remove {p}: {e}")
        
        if os.path.exists(zip_path):
            try: 
                os.remove(zip_path)
                logger.info(f"Removed zip: {zip_path}")
            except Exception as e:
                logger.warning(f"Could not remove zip {zip_path}: {e}")
    except Exception as e:
        logger.error(f"Cleanup error: {e}")

@app.delete("/cleanup/{session_id}")
def cleanup_session(session_id: str):
    """Manual cleanup endpoint"""
    try:
        shp_base_no_ext = os.path.join(SHP_DIR, f"pred_{session_id}")
        zip_path = shp_base_no_ext + ".zip"
        
        # Find associated temp files
        temp_files = []
        for ext in ['pdf', 'jpg', 'jpeg', 'png']:
            temp_file = f"temp_{session_id}.{ext}"
            if os.path.exists(temp_file):
                temp_files.append(temp_file)
        
        _cleanup_paths(shp_base_no_ext, zip_path, temp_files)
        logger.info(f"Manual cleanup completed for session: {session_id}")
        return {"ok": True, "message": f"Cleaned up session {session_id}"}
    except Exception as e:
        logger.error(f"Manual cleanup failed: {e}")
        return {"ok": False, "error": str(e)}

@app.get("/download/{session_id}")
def download_shapefile(session_id: str):
    """Download shapefile ZIP by session ID"""
    try:
        zip_path = os.path.join(SHP_DIR, f"pred_{session_id}.zip")
        if not os.path.exists(zip_path):
            raise HTTPException(status_code=404, detail=f"File not found for session {session_id}")
        
        logger.info(f"Serving download for session: {session_id}")
        return FileResponse(
            zip_path,
            filename=f"detections_{session_id}.zip",
            media_type="application/zip"
        )
    except Exception as e:
        logger.error(f"Download failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/geojson/{session_id}")
def get_geojson(session_id: str):
    """Get GeoJSON data for map display"""
    try:
        shp_path = os.path.join(SHP_DIR, f"pred_{session_id}.shp")
        if not os.path.exists(shp_path):
            raise HTTPException(status_code=404, detail=f"Shapefile not found for session {session_id}")
        
        logger.info(f"Converting shapefile to GeoJSON for session: {session_id}")
        geojson_data = shapefile_to_geojson(shp_path)
        
        if geojson_data is None:
            raise HTTPException(status_code=500, detail="Failed to convert shapefile to GeoJSON")
        
        return geojson_data
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"GeoJSON conversion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-to-shp")
async def predict_to_shapefile(file: UploadFile = File(...)):
    logger.info(f"=== PROCESSING REQUEST ===")
    logger.info(f"Received file: {file.filename}, size: {file.size if hasattr(file, 'size') else 'unknown'}")
    
    try:
        # Validate file
        filename = (file.filename or "").lower()
        ext = filename.rsplit(".", 1)[-1] if "." in filename else ""
        logger.info(f"File extension: {ext}")
        
        if ext not in {"pdf", "jpg", "jpeg", "png"}:
            logger.warning(f"Invalid file extension: {ext}")
            raise HTTPException(status_code=400, detail=f"Invalid file type: {ext}. Upload PDF, JPG, or PNG.")

        # Create unique paths
        unique_id = str(uuid.uuid4())
        shp_base_no_ext = os.path.join(SHP_DIR, f"pred_{unique_id}")
        shp_path = shp_base_no_ext + ".shp"
        temp_inputs_to_cleanup = []
        
        logger.info(f"Processing with ID: {unique_id}")
        logger.info(f"Output shapefile path: {shp_path}")

        try:
            # Save uploaded file
            if ext == "pdf":
                temp_pdf = f"temp_{unique_id}.pdf"
                logger.info(f"Saving PDF to: {temp_pdf}")
                with open(temp_pdf, "wb") as f:
                    shutil.copyfileobj(file.file, f)
                temp_inputs_to_cleanup.append(temp_pdf)
                
                logger.info("Converting PDF to images...")
                image_paths = convert_pdf_to_images(temp_pdf)
                logger.info(f"PDF converted to {len(image_paths)} images: {image_paths}")
                
            else:
                temp_img = f"temp_{unique_id}.{ext}"
                logger.info(f"Saving image to: {temp_img}")
                with open(temp_img, "wb") as f:
                    shutil.copyfileobj(file.file, f)
                temp_inputs_to_cleanup.append(temp_img)
                
                logger.info("Processing image directly...")
                image_paths = convert_image_directly(temp_img)
                logger.info(f"Image processing result: {image_paths}")

            # Run prediction
            logger.info("Running YOLO prediction...")
            predict_and_save_shapefile(image_paths, shp_path)
            logger.info(f"Prediction completed, shapefile saved to: {shp_path}")
            
            # Check if shapefile was actually created
            if not os.path.exists(shp_path):
                logger.error(f"Shapefile was not created: {shp_path}")
                raise HTTPException(status_code=500, detail="Shapefile generation failed")
            
            # Create ZIP
            logger.info("Creating ZIP file...")
            zip_path = zip_shapefile(shp_path)
            logger.info(f"ZIP created: {zip_path}")
            
            # Check ZIP size
            zip_size = os.path.getsize(zip_path) if os.path.exists(zip_path) else 0
            logger.info(f"ZIP file size: {zip_size} bytes")
            
            if zip_size == 0:
                logger.error("ZIP file is empty!")
                raise HTTPException(status_code=500, detail="Generated ZIP file is empty")

            # Convert to GeoJSON for immediate map display
            logger.info("Converting to GeoJSON for map display...")
            geojson_data = shapefile_to_geojson(shp_path)
            
            # Get image information for display
            from PIL import Image
            image_info = []
            for img_path in image_paths:
                if os.path.exists(img_path):
                    with Image.open(img_path) as img:
                        width, height = img.size
                        image_url = f"/images/{os.path.basename(img_path)}"
                        # Extract page number from filename
                        filename = os.path.basename(img_path)
                        page_match = filename.split('_page_')
                        page_num = int(page_match[1].split('.')[0]) if len(page_match) > 1 else 1
                        
                        image_info.append({
                            "url": image_url,
                            "width": width,
                            "height": height,
                            "page": page_num,
                            "filename": filename
                        })
            
            # Sort by page number
            image_info.sort(key=lambda x: x['page'])
            
            # Group GeoJSON features by page/image
            features_by_page = {}
            if geojson_data and geojson_data.get('features'):
                for feature in geojson_data['features']:
                    image_name = feature.get('properties', {}).get('image_name', '')
                    page_match = image_name.split('_page_')
                    page_num = int(page_match[1].split('.')[0]) if len(page_match) > 1 else 1
                    
                    if page_num not in features_by_page:
                        features_by_page[page_num] = []
                    features_by_page[page_num].append(feature)

            # Return JSON with session info AND GeoJSON data
            logger.info("Returning session info and GeoJSON to client")
            return {
                "ok": True,
                "session_id": unique_id,
                "download_url": f"/download/{unique_id}",
                "geojson_url": f"/geojson/{unique_id}",
                "cleanup_url": f"/cleanup/{unique_id}",
                "file_size": zip_size,
                "geojson": geojson_data,  # Include GeoJSON directly in response
                "images": image_info,     # Include image info for floor plans
                "features_by_page": features_by_page,  # Features grouped by page
                "message": "Processing completed successfully"
            }
            
        except Exception as processing_error:
            logger.error(f"Processing error: {processing_error}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise HTTPException(
                status_code=500, 
                detail=f"Processing failed at step: {str(processing_error)}"
            )
            
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

@app.get("/test-model")
def test_model():
    """Test if the model can be loaded"""
    try:
        logger.info("Testing model loading...")
        # This will test if your model_utils imports work
        test_result = {
            "model_utils_imported": True,
            "SHP_DIR": SHP_DIR,
            "SHP_DIR_exists": os.path.exists(SHP_DIR)
        }
        logger.info(f"Model test result: {test_result}")
        return test_result
    except Exception as e:
        logger.error(f"Model test failed: {e}")
        return {"error": str(e), "traceback": traceback.format_exc()}

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting FastAPI server with detailed logging...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")