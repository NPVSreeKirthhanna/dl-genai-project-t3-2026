# SurfaceGuard AI — Industrial Surface Defect Segmentation

**Name:** Sree Kirthhanna NPV  
**Student ID:** 24ds3000011

## Project overview

SurfaceGuard AI is a deep learning project to locate four types of defects in industrial surface images. The model predicts a separate pixel-level mask for each defect class.

I compared a U-Net trained from scratch, a pretrained ResNet18 U-Net and DeepLabV3-ResNet50. The main challenges were class imbalance, small defect regions and false predictions on clean surfaces. The final inference pipeline combines the original DeepLabV3, a fine-tuned DeepLabV3 and the pretrained U-Net, along with four-view test-time augmentation and class-specific thresholds.

**Best confirmed Kaggle leaderboard score:** 0.65999

## Models and inference

| Model | Purpose |
|---|---|
| Scratch U-Net | Baseline trained without pretrained weights |
| ResNet18 U-Net | Segmentation using a pretrained encoder |
| DeepLabV3-ResNet50 | Segmentation using multi-scale context |
| Fine-tuned DeepLabV3 | Additional model used in the final ensemble |

The final ensemble weights are 0.65 for fine-tuned DeepLabV3, 0.20 for the original DeepLabV3 and 0.15 for ResNet18 U-Net. Predictions are averaged across the original image, horizontal flip, vertical flip and both flips. Minimum mask areas are applied after class-specific probability thresholds.

## Folder structure

```text
dl-genai-project-t3-2026/
├── Competition/
│   ├── final-notebook.ipynb
│   ├── Main Notebook updated V7.ipynb
│   └── Notebook updated - V3.ipynb
├── Milestone 1/
│   └── milestone 1.ipynb
├── Milestone 2/
│   └── milestone-2.ipynb
├── Milestone 3/
│   └── milestone 3.ipynb
├── Milestone 4/
│   └── milestone-4.ipynb
├── Milestone 5/
│   └── milestone-5.ipynb
├── models/
│   ├── deeplabv3_resnet50_best.pth
│   ├── deeplabv3_pairwise_candidate_v4.pth
│   └── pretrained_unet_best.pth
├── app.py
├── requirements.txt
└── README.md
```

The `models/` directory and the Streamlit files are added for deployment. The uploaded repository archive does not contain the trained weights.

## Running the app

1. Place the three trained `.pth` checkpoint files in `models/` using the filenames shown above.
2. Install the packages using `pip install -r requirements.txt`.
3. Start the app using `streamlit run app.py`.
4. Upload a JPG or PNG industrial surface image to see the predicted masks.

The app uses the same ensemble weights, four-view augmentation, thresholds and minimum mask areas as the selected inference recipe. Predictions are for demonstration and should not be treated as a verified factory inspection system.

## Streamlit deployment

Push `app.py`, `requirements.txt`, `README.md` and the available model files to GitHub. Large checkpoint files may need Git LFS. In Streamlit Community Cloud, create an app from the repository, choose `app.py` as the entry point, and use Python 3.11 in the advanced deployment settings. The free hosting environment is CPU-based for this app, so inference may be slow or exceed available memory with the full three-model ensemble.
