# Ames Housing Price Predictor — CA02

A Streamlit interface for the final **Tuned Bagging Regression** pipeline from the Machine Learning and Pattern Recognition CA02 notebook.

The app supports an individual house-price estimate using a sample property as the starting point, editing original property features, and CSV batch predictions. The model was developed for historical Ames, Iowa sales (2006–2010); it is for education, not current property valuation.

## 1. Export the exact trained model from Colab

The model file **cannot be recreated from the notebook's saved output text**. It must be exported from a running Colab session in which the full training and GridSearchCV cells have actually executed.

1. Open the completed CA02 Colab notebook and choose **Runtime → Run all**. Ensure `final_model`, `X_train`, `X_test` and `y_train` exist.
2. Open `COLAB_EXPORT_CELL.py` from this package, copy its **entire contents** into one new code cell at the end of the notebook, and run it.
3. Colab should print `Saved and verified model predictions.` and download `ames_export.zip`.
4. Extract `ames_export.zip`. It contains the six files generated from your **own fitted pipeline**:
   - `ames_house_model.pkl`
   - `house_features.pkl`
   - `example_houses.csv`
   - `feature_schema.json`
   - `house_preprocessing.py`
   - `requirements.txt`
5. Copy those **six files** into this project folder, replacing the included `house_preprocessing.py` and the template `requirements.txt`.

**Important:** The `.pkl` contains the complete fitted imputation, absence-rule, encoding and Bagging model pipeline. Do not separately one-hot encode the Streamlit input.

## 2. Upload to GitHub

Create a GitHub repository and upload the **files inside this folder** (not the ZIP file as a single item):

```
app.py
house_preprocessing.py
ames_house_model.pkl       # produced in Colab
house_features.pkl         # produced in Colab
example_houses.csv         # produced in Colab
feature_schema.json        # produced in Colab
requirements.txt           # REPLACE with version-pinned Colab export
.streamlit/config.toml
README.md
```

`COLAB_EXPORT_CELL.py` may also be kept in the repository as a reference, but is not run by the hosted app.

If GitHub rejects the `.pkl` because it is over its 100 MB file limit, the notebook-generated model must be reduced or stored using a supported alternative; simply uploading the ZIP will not make the app load it.

## 3. Deploy with Streamlit Community Cloud

1. Go to https://share.streamlit.io/ and sign in with GitHub.
2. Choose **Create app → Deploy a public app from GitHub**.
3. Select the repository and branch containing the uploaded files.
4. Set the **main file path** to `app.py`.
5. In **Advanced settings**, choose a Python version compatible with the Colab version printed by the export cell. Use the same major/minor Python version if available.
6. Deploy. The app will install `requirements.txt` and load the saved model.

If dependencies fail, double-check that you replaced the template `requirements.txt` with the file written by the Colab export cell. Matching the training scikit-learn version is especially important.

## 4. Run locally (optional)

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Run those commands in the folder containing `app.py` and the six exported assets.

## 5. How the app works

**Predict one house:** Choose one of three genuine training examples, adjust main features such as living area, overall quality, year built and neighbourhood, and click **Predict sale price**. Other original features can be edited in the expanded section.

**Predict from CSV:** Download the CSV template or upload a CSV containing all **75 original predictor columns**. Additional columns are ignored when making predictions. The returned CSV includes `Predicted SalePrice`.

The `MS SubClass` column is deliberately treated as a string to preserve leading zeroes, and a literal `NA` value indicates the original dataset's documented absence category, not an ordinary missing value. Empty CSV cells represent missing data and are handled by the trained pipeline where appropriate.

## 6. Notes and limitations

- Cross-validation was used to select the model; the held-out test data was reserved for evaluation.
- The saved pipeline depends on `house_preprocessing.apply_absence_rules` being importable. Do not rename or remove that module.
- Use only files exported from the **same completed Colab run**. Mixing models, columns, or schemas from different runs can cause incorrect predictions.
- Input combinations with inconsistent property characteristics, unfamiliar categories, or years outside the training period may produce unreliable predictions.
- This project does not estimate today's real estate market values.
