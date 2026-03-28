# 2D Neurite Sholl Analysis FastAPI App

This project provides a local FastAPI web app for 2D neurite Sholl analysis from neuronal spheroid images.

The workflow is fully classical and does not use deep learning:

- image upload first
- grayscale preprocessing with contrast enhancement
- morphology-based spheroid and neurite segmentation
- skeletonization of neurites
- concentric ring intersection counting for Sholl analysis

## Project Structure

```text
sholl_webtool/
+-- app/
|   +-- __init__.py
|   +-- main.py
|   +-- preprocessing.py
|   +-- segmentation.py
|   +-- sholl.py
+-- main.py
+-- requirements.txt
+-- README.md
```

`main.py` remains the runnable entrypoint and now imports the modular app from `app/main.py`.

## Local Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app locally:

```bash
uvicorn main:app --reload
```

4. Open:

```text
http://127.0.0.1:8000
```

## Endpoints

- `/` : upload-first HTML interface
- `/analyze` : POST image analysis endpoint used by the form
- `/api/status` : JSON health endpoint
- `/docs` : FastAPI Swagger UI

## Notes

- Supported upload formats include PNG, JPG, TIFF, and BMP.
- Radius step is configured in pixels.
- If max radius is left blank, the app estimates it from the farthest detected neurite skeleton point.
- Segmentation quality depends on image contrast and foreground separation. Bright neurites on darker background work best with the default settings.

## Running Without Reload

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```
