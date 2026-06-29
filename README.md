# RoadSight: Road Pavement Surface Classification System

RoadSight is a Deep Learning project built for the **Delta Summer Internship (IIIT Allahabad)**. The goal is to detect and classify different types of road pavements in images. 

Rather than using pre-trained weights, this project defines and trains **three custom Convolutional Neural Network (CNN) architectures from scratch** on a 10-class dataset of 5,000 images, compares their performance, and deploys the model via an interactive Streamlit dashboard.

---

## 📁 Project Structure

```
RoadSight/
├── dataset/                    # Pavement image dataset (10 class directories)
├── models/                     # Saved weights (.pth) and comparison results
│   ├── categories.json         # Pavement category list
│   ├── metrics_summary.json    # Accuracy, parameter counts, classification reports
│   └── comparison_curves.png   # Performance comparison plots
├── src/
│   ├── dataset.py              # Data pipeline (preprocessing, split, augmentation)
│   ├── models_arch.py          # Custom PyTorch model definitions (Simple, Deep, Residual)
│   ├── train.py                # Model training, validation, and testing loops
│   └── utils.py                # Visualization and utility helper functions
├── app.py                      # Interactive Streamlit dashboard & inference app
├── requirements.txt            # Python package requirements
├── PROPOSAL.md                 # Project Proposal
└── README.md                   # Setup and execution instructions (this file)
```

---

## 🚀 Execution Instructions

Follow these steps to install packages, train the custom models, compare them, and run the Streamlit web dashboard.

### 1. Install Dependencies
Open your terminal (in VS Code, press `Ctrl + ~` to open the terminal) and run:
```bash
pip install -r requirements.txt
```
*This will install PyTorch (`torch`, `torchvision`), `matplotlib`, `seaborn`, `scikit-learn`, `pandas`, and `streamlit` if they are not already installed.*

---

### 2. Run Model Training & Comparison
To train all three custom models (`SimpleCNN`, `DeepCNN`, `ResidualCNN`) from scratch on the dataset, evaluate them on a test set, and generate the comparative performance graphs, run:
```bash
python src/train.py
```

#### What this script does:
1. **Preprocesses images** to $128 \times 128$ pixels.
2. Applies **data augmentations** (random rotation, flips, color jitters) to train set.
3. Automatically splits the dataset into a **stratified split**:
   - **80% Training** (4,000 images)
   - **10% Validation** (500 images)
   - **10% Testing** (500 images)
4. Trains the 3 models sequentially for 10 epochs.
5. Saves the best weights for each model in the `models/` directory.
6. Evaluates the models on the test set and exports:
   - **`models/comparison_curves.png`**: Plot comparing Training vs. Validation Loss and Accuracy.
   - **`models/metrics_summary.json`**: Comparison metrics (parameters count, test accuracy, classification reports).
   - **`models/<model>_conf_matrix.png`**: Individual confusion matrix heatmaps.

---

### 3. Launch the Streamlit Dashboard
Once training completes, start the interactive web application:
```bash
streamlit run app.py
```

#### Web Application Features:
* **📊 Model Comparison Tab**: View dynamic accuracy charts, parameter sizes, loss curves, confusion matrices, and detailed F1-scores.
* **🔍 Pavement Classification Tab**: Upload a custom road surface image, select a model, see predictions with confidence scores, and inspect **feature activation maps** (visualizing what patterns/textures the CNN filters detect in the image).
* **📝 Project Info Tab**: Overview of the methodology, network layers, and class definitions.

---

## 📈 Development Progress (June 24, 2026)

We have implemented the following enhancements to the repository:
1. **Model D - PavementNet:** Added a 4th custom model using Squeeze-and-Excitation (SE) attention blocks and residual skip connections to dynamically capture pavement textures.
2. **Dynamic Dashboard:** Updated `app.py` to handle any number of models dynamically (scaling the layout columns) and registered `PavementNet` in the UI.
3. **Training Progress (Currently Paused):**
   - **SimpleCNN:** Completed 10 epochs of training (weights saved in `models/`).
   - **DeepCNN:** Paused mid-training at Epoch 9.
   - **ResidualCNN & PavementNet:** Pending training execution.
