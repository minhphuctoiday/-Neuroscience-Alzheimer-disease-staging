# **HealthCoder - Alzheimer's Disease Classification**

> **Attribution & Fork Notice:** This repository is adapted and extended from the original [HealthCoder - Alzheimer's Disease Classification](https://github.com/Nirmit1910/alzheimers-detection) project created by [Nirmit Gupta](https://github.com/Nirmit1910), [B. Prithiraj](https://github.com/bprithiraj), and [Sarit Samyak Rath](https://github.com/SARIT42).

### Key Modifications & Extensions (by @minhphuctoiday et al.)

This fork rebuilds four of the original notebooks (CNN, CNN + XGBoost, ResNet50, VGG16) on one shared, tested
pipeline, retrains them on **one common data split**, and adds explainability (XAI). The results in this section
come from that pipeline. The sections further down (from *Project Overview* on) describe the original project, and
its *Model Performances* table holds the original authors' numbers.

#### New: OASIS-1 pipeline with a patient-level split (PyTorch, `pipeline/`)

The results below come from a dataset without patient IDs, split image by image, so they are probably optimistic
(*Limitations*). The new pipeline starts again on **OASIS-1** (Kaggle *imagesoasis* + `oasis_cross-sectional.csv`):

- the split is made on the **patient** table (age > 35, stratified by label x age)
  before any image is read, and checked by assertions (disjoint patients, MR1/MR2 sessions together, no identical
  image across splits, an identity probe);
- labels: by default **3 ordered classes** NonDemented (CDR 0) / VeryMild (CDR 0.5) / MildModerate (CDR >= 1),
  144 / 58 / 23 patients; `configs/binary.yaml` gives the 2-class problem (NonDemented / Demented) of versions 1-2;
- four models on one ResNet50 backbone, evaluated per **patient** on the same test patients: frozen features +
  XGBoost, mean-pooling MIL, attention MIL, and AttentionMS-Net adapted to ResNet50 (multi-scale projection + CBAM);
  with 3 classes the MIL models end in an ordinal (cumulative-link) head, and the metrics are balanced accuracy and
  quadratic weighted kappa (decision = most probable class), cumulative AUCs, always next to an age-only baseline;
- optional per-image CLAHE (ablation switch), no cropping, aspect ratio kept;
- Grad-CAM / Grad-CAM++ at `layer4` with the same maths as `src/xai.py` (moved to `src/cam_core.py`), plus the
  attention weights to pick the top slices.

Status: code and tests done (`python -m tests.pipeline_test`, synthetic data). First real run (one patient-level
split, 45 test patients, tag `v1-holdout-baseline`, numbers in `results/v1_holdout_seed42/`): test AUC 0.72-0.82, **no
model is significantly better than a baseline that only knows the age**, and the scores grow with age even among healthy
people. A patient-level **k-fold** (`python -m pipeline cv`, every patient tested once) was then run on all 225 patients
(version 2, 2 classes, tables in `results/v2_kfold5_seed42/`): pooled AUC 0.73-0.79 against 0.71 for age alone; among
patients of the same age group every model beats the age-only baseline (AUC 0.63-0.71 against 0.51). Version 3 (current
default) switches to the 3 ordered classes: balanced accuracy 0.39-0.48, **no model beats the age-only baseline (0.495)**.
Version 4 (`configs/age60.yaml`) keeps the 166 patients aged 60 or more, where age alone no longer separates the classes
(AUC about 0.46), and uses simpler models: frozen ResNet50 features + logistic regression, compared with XGBoost, a
fine-tuned ResNet50, brain-atrophy measures on aligned slices and a fusion. It is not trained on the real data yet. All
versions: [`version.md`](version.md).
Everything is driven by `configs/*.yaml`. Details (in Vietnamese): [`docs/PIPELINE_OASIS.md`](docs/PIPELINE_OASIS.md).

```bash
.venv\Scripts\python -m pip install -r requirements-pipeline.txt
.venv\Scripts\python -m tests.pipeline_test
python -m pipeline all --config configs/oasis1.yaml [--config configs/kaggle.yaml]
python -m pipeline cv  --config configs/oasis1.yaml [--folds 0 1]     # patient-level 5-fold, then pooled evaluation
python -m pipeline cv  --config configs/oasis1.yaml --config configs/binary.yaml   # the same with 2 classes
python -m pipeline cv  --config configs/oasis1.yaml --config configs/age60.yaml    # version 4: patients aged 60+
```

#### What changed

- **One data split for every model:** `splits/split_seed42.csv` (stratified 80/10/10, seed 42, md5 of every image;
  removed on 2026-12-17 with the trained weights, `python -m src.split_data` rebuilds the same file). The original
  notebooks each split the data themselves (the CNN with a different seed from the others), so the models were not
  all tested on the same images.
- **Shared code in `src/`** instead of copy-pasted cells:
  - validation and test images are never shuffled and are read together with their labels, so reports and
    confusion matrices line up;
  - pixels are rescaled exactly once, and ResNet50/VGG16 get their ImageNet preprocessing inside the model;
  - the best epoch (lowest validation loss) is always restored;
  - the hybrid model uses the 32 features of the trained CNN (layer `features`), and XGBoost is tuned on validation.
- **Choices made on the validation set, test set used once:** CNN augmentation, image size (128 vs 224 px),
  classification head, and whether to keep fine-tuning.
- **More honest metrics:** balanced accuracy, macro-F1 with bootstrap 95% CI, quadratic weighted kappa (QWK), MCC,
  ROC-AUC, McNemar tests.
- **Explainability:** Grad-CAM / Grad-CAM++ for ResNet50 and VGG16, SHAP + Eigen-CAM for the hybrid model, all
  checked with the same faithfulness tests.
- **Automated checks** in `tests/`.
- **Streamlit app rewritten** (`App/`): it now runs the four pipeline models, on one or many images, with heatmaps
  and a results dashboard (see *Streamlit app* below).
- **Scope:** only the four notebooks above are part of the pipeline. The other notebooks (VGG19, MobileNetV2,
  InceptionV3, DenseNet169, EfficientNetB0, VGG hybrid, `Machine Learning/`, `Comparison/`) are unchanged.
- **Full list of fixes:** `log.md` (Vietnamese).

#### Results (test set: 640 images, same split for every model)

| Model | Setup chosen on validation | Accuracy [95% CI] | Balanced acc. | Macro-F1 [95% CI] | QWK | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|
| CNN | no augmentation, balanced class weights | 0.989 [0.980–0.997] | 0.993 | 0.990 [0.981–0.997] | 0.982 | 0.982 | 1.000 |
| CNN + XGBoost | 32 CNN features → XGBoost | 0.978 [0.967–0.989] | 0.982 | 0.983 [0.973–0.991] | 0.972 | 0.964 | 0.999 |
| VGG16 | 224 px inside the model, last block fine-tuned | 0.953 [0.938–0.969] | 0.962 | 0.960 [0.945–0.973] | 0.930 | 0.923 | 0.995 |
| ResNet50 | 224 px inside the model, last block fine-tuned | 0.939 [0.920–0.956] | 0.952 | 0.948 [0.931–0.964] | 0.930 | 0.900 | 0.991 |

- **CNN vs CNN + XGBoost:** McNemar p = 0.065 (9 vs 2 discordant images), so XGBoost does not significantly change
  the CNN's predictions.
- **These scores are probably optimistic.** The dataset has no patient IDs, so slices of the same person can end up
  in both train and test (see *Limitations* below).

#### Explainability (XAI)

| Task | Notebook | Finding |
|---|---|---|
| T07/T08 | [`xai_gradcam/gradcam_resnet50_vgg16.ipynb`](xai_gradcam/gradcam_resnet50_vgg16.ipynb) | **Use Grad-CAM.** It passes the model-randomization sanity check, and its map changes with the class being explained. Grad-CAM++ looks smoother but fails both: on these models it is close to the class-agnostic mean activation. Neither method significantly beats random regions of the same size on deletion/insertion |
| T09 | [`xai_hybrid/hybrid_xai.ipynb`](xai_hybrid/hybrid_xai.ipynb) | SHAP-CAM and Eigen-CAM both beat random regions on insertion (Holm-corrected p < 1e-4), not on deletion |

A heatmap is an *estimate* of what the **model** uses, and it does not show where the disease is. Methods, metrics and how to read them:
[`docs/XAI.md`](docs/XAI.md).

#### Quick start

Tested with Python 3.11 and TensorFlow 2.15.1, on CPU.

```bash
# 1. Environment
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt      # Linux/macOS: .venv/bin/python

# 2. Data: download the Alzheimer MRI Preprocessed Dataset from Mendeley Data
#    (https://data.mendeley.com/datasets/3r8hw8wmmk/1) and unzip it under data/ (git-ignored), then build
#    data/Splitted/{train,val,test} from the committed split (checks the md5 of every image):
.venv\Scripts\python -m src.split_data --data-dir "data/raw/download/Alzheimer (Preprocessed Data)"

# 3. Check the code on tiny fake data (no real data needed)
.venv\Scripts\python -m tests.smoke_test

# 4. Train and evaluate. Executed notebooks are saved in place.
#    Times on an i5-1235U laptop: cnn ~20 min, hybrid <1 min, resnet50 ~2 h, vgg16 ~5 h, gradcam ~45 min
.venv\Scripts\python -m tests.run_notebooks cnn hybrid resnet50 vgg16 gradcam

# 5. XAI checks
.venv\Scripts\python -m tests.xai_test             # Grad-CAM math + the trained models
.venv\Scripts\python -m tests.xai_hybrid_compat    # T09 notebook reproduces the hybrid's predictions
```

- **Trained models are not in git.** `weights/` is git-ignored, and `resnet50.keras` (117 MB) is over GitHub's
  100 MB file limit. Get them from the team's shared folder, or retrain with step 4.
- **Contents of the model files:** inputs, outputs and layer names are documented in
  [`docs/MODEL_CONTRACT.md`](docs/MODEL_CONTRACT.md).
- **Opening the notebooks in Jupyter:** use the `.venv` kernel and run from inside the repository.

#### Streamlit app

The app needs the trained models in `weights/` and, for the dashboard, the saved results in `outputs/`. It runs in
**its own environment**: Streamlit cannot be installed next to TensorFlow 2.15 in `.venv` without breaking
TensorFlow (protobuf), so `App/requirements.txt` pins Streamlit 1.60.

```bash
py -3.11 -m venv .cache\app-venv
.cache\app-venv\Scripts\python -m pip install -r App\requirements.txt
.cache\app-venv\Scripts\streamlit run App\streamlit_app.py       # opens http://127.0.0.1:8501
.cache\app-venv\Scripts\python -m tests.app_test                  # app checks (models, pages)
```

| Page | What it does |
|---|---|
| **Dự đoán** (predict) | One or many images (upload, or a random sample of the test set), any of the 4 models side by side. Per image: predicted class and probability for each model, ✓/✗ when the true class is known (from the file name, e.g. `mild_104.jpg`), agreement between models, CSV export. Colour or non-128 px images are converted to grey 128×128 the way the training pipeline reads images, and the app says so. |
| **Vùng mô hình dựa vào** (heatmaps) | Grad-CAM for CNN, ResNet50 and VGG16, SHAP-CAM for CNN + XGBoost; optionally Grad-CAM++ and Eigen-CAM for comparison. Each map carries the result of the XAI checks (sanity check, class sensitivity, deletion/insertion), and one panel compares the maps of the 4 classes. |
| **Kết quả sau train** (dashboard) | Test or validation metrics with 95% CI, per-class recall/precision/F1, confusion matrices, McNemar tests, training curves, how each configuration was chosen, XAI check tables. Read from `outputs/`, nothing is recomputed. |

The heatmaps highlight the parts of the image that each method *estimates* the **model** uses. The estimate can be
wrong: for ResNet50 and VGG16, hiding the highlighted regions did not change the prediction significantly more than
hiding random regions. The heatmaps do not show the cause of the disease or where a lesion is, and the app says so
on that page.

#### New files and folders

| Path | Content |
|---|---|
| `src/` | shared code: config, split, data loading, models, training, evaluation, hybrid features, XAI |
| `splits/split_seed42.csv` | the common train/val/test split of the Keras pipeline (removed on 2026-12-17; `python -m src.split_data` rebuilds it) |
| `pipeline/`, `configs/` | OASIS-1 PyTorch pipeline and its configuration (`docs/PIPELINE_OASIS.md`) |
| `splits/oasis1_<labels>_patients_seed42.csv` | patient-level OASIS-1 split, written by `python -m pipeline split` (`<labels>` = `cdr3` for 3 classes, `binary` for 2) |
| `splits/oasis1_<labels>_kfold5_seed42_fold<k>.csv` | one patient-level split per fold of `python -m pipeline cv` |
| `results/v1_holdout_seed42/` | small result files of the first real run (weights are not in git) |
| `results/v2_kfold5_seed42/` | result tables of the k-fold run on all 225 patients (version 2) |
| `requirements-pipeline.txt` | extra packages of the PyTorch pipeline |
| `tests/` | smoke tests, notebook runner, XAI tests, app tests, `pipeline_test.py` + `oasis_fixture.py` (PyTorch pipeline) |
| `App/` | Streamlit app: `streamlit_app.py` (pages), `app_core.py` (models, images, heatmaps, dashboard data), `charts.py`, `requirements.txt` (separate environment) |
| `xai_gradcam/`, `xai_hybrid/` | XAI notebooks (T07/T08, T09) |
| `docs/` | `MODEL_CONTRACT.md`, `LIMITATIONS.md`, `XAI.md` (in Vietnamese) |
| `log.md` | change log: every code change, with the reason (in Vietnamese) |
| `data/`, `weights/`, `outputs/` | generated locally, git-ignored |

#### Limitations

- **Possible patient leakage:** the dataset gives no patient IDs, so slices of one person may be in both train and
  test. The scores above are probably optimistic, and the heatmaps may partly reflect "this person's brain" rather
  than the disease stage.
- **Moderate Demented:** only 64 images in total (7 in the test set), so its per-class numbers are very uncertain.
- **The app is a teaching tool, not a diagnostic one.** The models were trained on one preprocessed dataset; on
  MRI from other scanners or other preprocessing their predictions are unreliable, even when they look confident.
  The original `App/model.h5` was removed on 2026-12-17 (unused, of unknown origin).

Details: [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).


![image](https://github.com/Nirmit1910/alzheimers-detection/assets/65971697/eeec3530-cccd-42c1-a449-4bcfbe283f2a)


<img align="right" height="200" alt="img" src="https://neurosciencenews.com/files/2023/03/alzheimers-ai-neurosicneces-public.jpg" padding="3px"  />


## Project Overview

HealthCoder is a project focused on the classification of Alzheimer's disease using advanced AI techniques and brain MRI (Magnetic Resonance Imaging) images. The goal of the project is to develop an accurate and robust model that can assist in the early detection and diagnosis of Alzheimer's disease.

## Objective

The objective of the project is to leverage AI techniques and machine learning algorithms to classify brain MRI images into different stages of Alzheimer's disease. By accurately identifying the disease's progression, the model can aid healthcare professionals in making timely diagnoses and developing appropriate treatment plans.

The specific objectives of the project are as follows:

1. Preprocess the MRI images to enhance their quality, remove noise, and standardize the data.

2. Develop and train deep learning models using TensorFlow and Keras to accurately classify MRI images into different stages of Alzheimer's disease. Optimize and fine-tune the models to achieve high classification accuracy, precision, recall, and other performance metrics.

3. Evaluate the trained models using appropriate evaluation metrics and compare their performance to identify the most effective model.

4. Visualize the results, including the MRI images, model predictions, and evaluation metrics, to facilitate interpretation and analysis. Create a comprehensive report summarizing the project, including the methodology, results, limitations, and potential areas for further improvement.

## Dataset: Alzheimer MRI Preprocessed Dataset

<img align="center" alt="img" src="https://user-images.githubusercontent.com/77446629/242084454-97acbe96-06cb-4eda-a236-2476db3f165a.png" padding="3px"  />

> **Fork note:** this fork uses the same dataset from Mendeley Data
> ([3r8hw8wmmk](https://data.mendeley.com/datasets/3r8hw8wmmk/1)), because the Kaggle download did not work for us.

The project utilizes the [Alzheimer MRI Preprocessed Dataset](https://www.kaggle.com/datasets/sachinkumar413/alzheimer-mri-dataset) obtained from Kaggle. The dataset consists of 6400 preprocessed MRI images, resized to 128 x 128 pixels, representing different stages of Alzheimer's disease.

### Dataset Details

- Total Images: 6400
- Classes:
  - Class 1: Mild Demented (896 images)
  - Class 2: Moderate Demented (64 images)
  - Class 3: Non Demented (3200 images)
  - Class 4: Very Mild Demented (2240 images)


## Technologies Used

- TensorFlow: An open-source machine learning framework used for building and training deep learning models.
- Keras: A high-level neural networks API that runs on top of TensorFlow. It provides an intuitive interface for designing and training models.
- Pandas: A powerful data manipulation library used for data preprocessing and analysis.
- Matplotlib: A popular plotting library used for data visualization, including the visualization of MRI images and performance metrics.
- NumPy: A fundamental library for scientific computing in Python, used for numerical operations and array manipulation.
- Scikit-learn: A machine learning library that provides tools for data preprocessing, model evaluation, and performance metrics.

## Data Preprocessing and Augmentation

> **Fork note:** this section describes the original pipeline. The rebuilt notebooks no longer use it: they read
> the committed split (`splits/split_seed42.csv`, removed on 2026-12-17) and do not shuffle validation/test images. See
> *Key Modifications & Extensions* at the top.

In the initial steps of the project, the dataset of Alzheimer's disease brain MRI images undergoes preprocessing and augmentation to enhance the data quality and increase the robustness of the model. The following steps are performed:

- Splitting the Dataset: The original dataset, obtained from Kaggle, is split into train, validation, and test sets.
- Image Preprocessing: The images are resized to 128 x 128 pixels.
- Data Augmentation: The training data is augmented using techniques such as rescaling, shearing, and zooming to increase its diversity and improve the model's ability to generalize.
- Data Normalization: The validation and test data are rescaled for normalization.
- Directory Setup: Directories are set up to specify the location of the split images for the train, validation, and test sets.
- ImageDataGenerators: The Keras `ImageDataGenerator` is used to generate batches of augmented images for the training set and normalized images for the validation and test sets.
- Class Mode: The class mode is set to 'categorical' to support multi-class classification.

These steps ensure that the dataset is properly prepared for training and evaluating deep learning models for the classification of Alzheimer's disease using brain MRI images.

Please refer to the code provided for more details on the implementation.

```python
import splitfolders
from keras.preprocessing.image import ImageDataGenerator
# Set the path of the directory containing the original images
input_folder = '/kaggle/input/alzheimer-mri-dataset/Dataset'
output_folder = '/kaggle/working/Splitted'
train_ratio = 0.8
validation_ratio = 0.1
test_ratio = 0.1
# Split the images into train-validation-test sets
splitfolders.ratio(input_folder, output_folder, seed=42, ratio=(train_ratio, validation_ratio, test_ratio))
# Define the ImageDataGenerators for data augmentation and normalization
train_datagen = ImageDataGenerator(rescale=1./255, shear_range=0.2, zoom_range=0.2)
validation_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)
# Set the directories for train, validation, and test sets
train_dir = '/kaggle/working/Splitted/train'
validation_dir = '/kaggle/working/Splitted/val'
test_dir = '/kaggle/working/Splitted/test'
# Create generators for train, validation, and test sets
train_generator = train_datagen.flow_from_directory(train_dir, target_size=(128, 128), shuffle=True, seed=SEED, batch_size=64, class_mode='categorical')
validation_generator = validation_datagen.flow_from_directory(validation_dir, target_size=(128, 128), seed=SEED, shuffle=True, batch_size=64, class_mode='categorical')
test_generator = test_datagen.flow_from_directory(test_dir, target_size=(128, 128), shuffle=True, seed=SEED, batch_size=64, class_mode='categorical')
```


## AI Models Used

> **Fork note:** only the CNN, CNN + XGBoost, ResNet50 and VGG16 notebooks were rebuilt and retrained in this fork.
> The links below point to the original authors' versions.

The project incorporates the following AI models for Alzheimer's disease classification:

### 1. CNN Models

The project utilizes various CNN models for classification:

- Custom CNN architecture
- CNN (Convolutional Neural Network) [Implementation Notebook](https://github.com/Nirmit1910/alzheimers-detection/blob/main/CNN/alzheimer-detection-cnn%20(1).ipynb)

### 2. Transfer Learning Models

The project employs transfer learning using pre-trained models:


- VGG16: [Implementation Notebook](https://github.com/Nirmit1910/alzheimers-detection/blob/main/Transfer%20Learning/alzeihmer-vgg.ipynb)
- VGG19: [Implementation Notebook](https://github.com/Nirmit1910/alzheimers-detection/blob/main/Transfer%20Learning/alzeihmer-vgg.ipynb)
- ResNet: [Implementation Notebook](https://github.com/Nirmit1910/alzheimers-detection/blob/main/Transfer%20Learning/alzheimer-resnet50.ipynb)
- MobileNetV2: [Implementation Notebook](https://github.com/Nirmit1910/alzheimers-detection/blob/main/Transfer%20Learning/alzheimer-mobilenetv2.ipynb)
- InceptionV3: [Implementation Notebook](https://github.com/Nirmit1910/alzheimers-detection/blob/main/Transfer%20Learning/alzheimers-inceptionv3.ipynb)
- DenseNet169: [Implementation Notebook](https://github.com/Nirmit1910/alzheimers-detection/blob/main/Transfer%20Learning/alzheimer-densenet169.ipynb)
- EfficientNetb0: [Implementation Notebook](https://github.com/Nirmit1910/alzheimers-detection/blob/main/Transfer%20Learning/alzheimer-efficientnetb0.ipynb)



### 3. Machine Learning Models

The project includes traditional machine learning algorithms for classification:

- Logistic Regression
- SVM (Support Vector Machine)
- Random Forest
-  [Implementation Notebook](https://github.com/Nirmit1910/alzheimers-detection/blob/main/Machine%20Learning/alzheimer-pca-ml.ipynb)


### 4. Hybrid Deep Learning Models

The project implements hybrid deep learning models combining deep learning with other algorithms:

- Alzheimer-CNN-with-XGBoost-GNB-SVM: A hybrid model combining CNN with XGBoost, Gaussian Naive Bayes (GNB), and SVM algorithms. [Implementation Notebook](https://github.com/Nirmit1910/alzheimers-detection/blob/main/Hybrid%20Learning/alzeihmer-cnn-with-xgboost-gnb-svm.ipynb)

- Alzheimer-VGG-with-SVM-GNB-XGBoost: A hybrid model combining VGG16 with SVM, GNB, and XGBoost algorithms. [Implementation Notebook](https://github.com/Nirmit1910/alzheimers-detection/blob/main/Hybrid%20Learning/alzeihmer-vgg-with-svm-gnb-xgboost.ipynb)


## Model Performances

> **Fork note:** these are the original authors' numbers, obtained with the original code (each notebook made its
> own split, the CNN with a different seed; test generators were shuffled). This fork did not reproduce them; for results on one common split,
> see *Results* at the top.

The following table shows the evaluation metrics for different models used in the HealthCoder project:

### Transfer Learning and Conventional CNN

| Model       | Test Loss | Test Accuracy | Test AUC | Test Precision | Test Recall |
|-------------|-----------|---------------|----------|----------------|-------------|
| VGG16       | 0.193     | 0.927         | 0.993    | 0.928          | 0.924       |
| VGG19       | 0.279     | 0.897         | 0.986    | 0.898          | 0.891       |
| ResNet      | 0.324     | 0.900         | 0.982    | 0.903          | 0.897       |
| MobileNetV2 | 0.941     | 0.581         | 0.842    | 0.620          | 0.483       |
| InceptionV3 | 0.426     | 0.858         | 0.974    | 0.867          | 0.852       |
| DenseNet169 | 0.304     | 0.896         | 0.981    | 0.899          | 0.889       |
| EfficientNetb0 | 0.110  | 0.962         | 0.997    | 0.964          | 0.962       |
| CNN         | 0.035     | 0.991         | 0.999    | 0.991          | 0.991       |

### Machine Learning Models


|      Model            | Accuracy | Precision | Recall |
|-----------------------|----------|-----------|--------|
| Logistic Regression   |   0.75   |    0.81   |  0.73  |
|        SVM            |   0.99   |    0.99   |  0.99  |
|    Random Forest      |   0.71   |    0.64   |  0.42  |



## Overall Accuracy of all Models Comparison Plot

![image](https://github.com/Nirmit1910/alzheimers-detection/assets/65971697/0f74ee71-646b-4b7f-9319-8af7cada0cbf)

This plot shows that we get our highest accuracies from our **Conventional CNN model** and **PCA-SVM model** . While other models have also acquired quite decent accuracies.

For more of these plots over different performance metrics such as loss, precison, recall, auc etc. do check out [comparison plots](https://github.com/Nirmit1910/alzheimers-detection/tree/main/Comparison/Plots) folder and the [comparison notebook](https://github.com/Nirmit1910/alzheimers-detection/blob/main/Comparison/all-model-comparison.ipynb).



## Future Scope and Limitations
- Larger and more diverse datasets: Acquiring larger and more diverse datasets can help improve the performance and generalizability of the CNN model.
- Multi-modal data fusion: Incorporating multiple imaging modalities, such as functional MRI (fMRI), positron emission tomography (PET), or cerebrospinal fluid (CSF) biomarkers, along with MRI data, can provide complementary information for more accurate prediction. 
- Longitudinal analysis: Alzheimer's disease is a progressive condition that evolves over time. Incorporating longitudinal data and analyzing disease progression can offer valuable insights into the temporal patterns and changes in brain structures.
- Integration with clinical data: Combining MRI data with clinical information, such as cognitive test scores, medical history, genetic data, or lifestyle factors, can lead to a more comprehensive and accurate prediction model. 


## References

- https://www.biorxiv.org/content/10.1101/070441v4.full.pdf
- https://www.proquest.com/openview/13f1237a0a57216debf783897664a462/1?pq-origsite=gscholar&cbl=4424409
- https://www.mdpi.com/2075-4418/12/8/1833
- https://www.sciencedirect.com/science/article/pii/S0010482521003310
- https://philpapers.org/archive/ALMCOA.pdf
- https://github.com/LinLLiu/AD


## Authors/Contributors

- [B. Prithiraj](https://github.com/bprithiraj)
- [Nirmit Gupta](https://github.com/Nirmit1910)
- [Sarit Samyak Rath](https://github.com/SARIT42)

