# Soil Surface Classifier (Streamlit)

A mobile-friendly web app that classifies a top-down photo of a soil surface as **Gravel**, **Sand** or
**Silt-Clay**. It uses MobileNetV3-Small (about 3 MB), fine-tuned on Soil_Material_Surface_Dataset.

## Files

```
soil_app/
├── app.py                  # Streamlit UI
├── soil_model.py           # model loading, prediction, Grad-CAM, patch map
├── requirements.txt        # CPU-only PyTorch, Streamlit
├── .streamlit/config.toml  # theme and upload limit
└── models/
    ├── model_config.json   # required: classes, input size, normalisation
    └── mobilenet_v3_small.pth
```

## Run locally

```powershell
pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy to Streamlit Community Cloud (for phone testing)

1. Create a GitHub repository and push the **contents of this `soil_app` folder** to it.
   `.gitignore` already leaves out the training CSVs and plots and the unused EfficientNet weights.
2. Go to https://share.streamlit.io, sign in with GitHub, and select **Create app → Deploy a public app from GitHub**.
3. Choose the repository and branch, and set **Main file path** to `app.py`.
   If you pushed the whole project instead, use `soil_app/app.py`.
4. Under **Advanced settings**, choose Python **3.12**, then click **Deploy**. The first build takes a few minutes.
5. Share the `https://<name>.streamlit.app` link. Testers open it on a phone and allow camera access.

## Testing on a phone

- **Language**: switch between English and Bangla with **EN / বাংলা** at the top. To open the app in
  Bangla directly, share the link with `?lang=bn` at the end, for example `https://<name>.streamlit.app/?lang=bn`.
- **Camera tab**: takes a photo in the browser. Tap the switch-camera button to use the rear camera.
- **Upload tab**: on a phone this can open the normal camera app, which gives a sharper photo.
- After each prediction, testers can select the **actual material**. The **Test log** shows accuracy for
  the checked photos and can be downloaded as a CSV. Download it before closing the page,
  because the log is kept only for that browser session.
