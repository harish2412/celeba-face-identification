# CelebA Face Identification

Identifies which celebrity is in a face photo, out of 5,000 identities from the CelebA dataset. Several pretrained CNN backbones are fine-tuned with an ArcFace head and compared.

Phase 1 of an IE 7615 project. Phase 2 is [celeba-multi-face-detection](https://github.com/harish2412/celeba-multi-face-detection).

## About the project

This was a Group 6 project for IE 7615 Deep Learning for AI at Northeastern University. The team was Gayatri Nair, Harrish Ebi Francis Peter Joshua, Priyanka Raj Rajendran, and me. The milestone report is `Face_Identification_Report.pdf`.

The larger idea was an automated class attendance system. This first phase answers the single-face question, which is who is in this photo.

## How it works

**Data.** The notebook uses CelebA's aligned images and identity file. It keeps identities with at least 12 images and takes the top 5,000. Each identity is capped at 15 training, 4 validation, and 5 test images. Only identities seen in training appear in validation and test.

**Training.** Images are resized and cropped to 224×224, with random crops and flips for training. Each backbone comes from timm with ImageNet weights and gets an ArcFace head. The ArcFace margin ramps from 0.15 to 0.50. Training runs for 15 epochs with AdamW, a cosine learning rate schedule, batch size 64, mixed precision, and seed 42.

**Backbones.** ConvNeXt-Base, EfficientNet-B3, EfficientNet-B4, and ResNet-50.

## Results

Top-1 and Top-5 accuracy, from the results table in `Face_Identification_Report.pdf`. The same table is in the notebook output.

| Model | Val Top-1 | Test Top-1 | Test Top-5 |
|---|---|---|---|
| ConvNeXt-Base | 92.89% | 92.36% | 96.05% |
| EfficientNet-B4 | 86.23% | 86.03% | 92.53% |
| EfficientNet-B3 | 85.11% | 84.80% | 92.09% |
| ResNet-50 | 68.04% | 67.77% | 80.40% |

The training curves are in `visualization_graphs/`.

## Tech

- PyTorch and timm
- ArcFace loss
- Google Colab with an A100 GPU

## How to run

The notebook is written for Google Colab.

1. Put the CelebA archive in your Google Drive as `MyDrive/archive.zip`.
2. Open `CelebA_Image_Identification.ipynb` in Colab with a GPU runtime.
3. Run the cells in order. The notebook mounts Drive, extracts the data, trains each backbone, and saves a checkpoint per model.

`test_data/` has two sample photos for trying a trained model.

## Project structure

```
CelebA_Image_Identification.ipynb   Data prep, training, and evaluation
Face_Identification_Report.pdf      Milestone report
visualization_graphs/               Accuracy curves and final comparison
test_data/                          Sample photos for inference
```
