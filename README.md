# Esteva et al. 2017 on HAM10000, in PyTorch

A PyTorch reimplementation of the method in Esteva et al., *Dermatologist-level classification of skin cancer with deep neural networks* (Nature 542, 115-118, 2017), trained and evaluated on HAM10000, a public dermoscopic skin lesion dataset. Deep Learning course project, December 2026.

The notebook here is the executed copy: every cell was run on a Colab GPU and all outputs (per-class tables, ROC curves, confusion matrices, t-SNE, saliency maps) are saved inside it.

## What the project does

The paper is a method more than a single model: fine-tune an ImageNet-pretrained Inception v3 end to end on dermatologist-labelled skin images, then answer coarser clinical questions by summing the probabilities of descendant classes in a disease taxonomy. This project adapts that method to HAM10000 and reports three results, kept separate because they answer different questions:

1. **7-class classification** of the seven HAM10000 diagnoses.
2. **Malignant vs benign**, obtained by summing the seven class probabilities the way the paper sums child classes, with no retraining.
3. **Melanoma vs nevus**, a dedicated binary model, the closest analogue of the paper's second task.

It also reproduces the paper's analyses: per-class ROC and AUC, confusion matrices, t-SNE of the 2,048-dimensional penultimate layer, and L1 saliency maps.

Method in short: torchvision Inception v3 with ImageNet weights, 299x299 input, every layer trainable, auxiliary head kept (loss = main + 0.4 x aux), class-weighted cross-entropy, the paper's augmentation (random rotation 0-359 degrees, largest inscribed rectangle crop, vertical flip with p = 0.5), RMSProp at lr 1e-3 (momentum 0.9, alpha 0.9, epsilon 0.1), StepLR dividing the rate by 16 every 5 epochs, batch 32, seed 42, 15 epochs per model on one Colab GPU.

## Results

One run, one grouped split, seed 42. The test set is 997 images for the 7-class task and 778 for the binary task (98 melanomas, 680 nevi).

| Task | Metric | Result |
| --- | --- | --- |
| 7-class | accuracy | 0.657 |
| 7-class | macro one-vs-rest AUC | 0.8951 |
| 7-class | melanoma recall | 0.520 |
| malignant vs benign (probability sum, no retraining) | AUC | 0.8343 |
| melanoma vs nevus | AUC | 0.8988 (bootstrap 95% CI 0.869-0.926) |
| melanoma vs nevus | sensitivity | 0.7755 at threshold 0.480 chosen on validation |
| melanoma vs nevus | specificity | 0.8147 |

### The weak spot

Accuracy hides the failure that matters. In the 7-class model melanoma recall is 0.520, and melanoma is the weakest ROC curve in the plot (AUC 0.79) even though the macro figure is 0.8951. In the dedicated binary model, 22 of 98 melanomas are not flagged at the validation-chosen threshold, while 126 of 680 nevi are flagged. A missed melanoma is a missed cancer; a flagged nevus is an unnecessary biopsy. This project reports the neutral Youden point, not a clinically appropriate operating point, and it cannot choose where on that trade-off a real screening tool should sit.

The other limits, all written up in the report:

- The learning rate had decayed to about 3.9e-6 by epoch 10, so the last five epochs added nothing measurable. The model hit the ceiling of its schedule, not of the data.
- The test set is a held-out slice of the same dataset, with the same acquisition and labelling process, so these numbers are optimistic relative to an independent cohort.
- HAM10000 has no patient identifier. The split groups by `lesion_id`, so no lesion straddles two splits, but two different lesions from one patient can.
- One split and one seed, so run-to-run variance is not measured.
- No dermatologist classified these images, so nothing here is evidence of dermatologist-level performance.

Against the paper: the paper reports AUC 0.94 and 0.96 for melanoma vs nevi on photographs and 0.91 and 0.94 on dermoscopy, on biopsy-proven test sets drawn from sources independent of training, with a network trained on 129,450 clinical images across 2,032 diseases and 757 fine-grained classes. Those images are not public. This is a classroom adaptation of the method on a smaller public dataset, not a replication of its numbers.

## Repo layout

```
.
├── Esteva2017_skin_cancer_HAM10000_pytorch.ipynb   executed notebook: setup, training, evaluation, figures
├── docs/
│   ├── Esteva2017_HAM10000_report.pdf              final report: full results, figures, limitations
│   ├── Project_Proposal.pdf                        course proposal
│   └── DL_Project_Explainer_AR.pdf                 Arabic explainer of the project, for the team
├── requirements.txt
└── .gitignore
```

## How to run it

1. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   On Colab, torch and torchvision are already installed; the notebook's setup cell installs the rest if anything is missing.

2. Get the data. It is **not** in this repo (see below). The notebook has a one-click setup cell that downloads the three HAM10000 files from the official Harvard Dataverse record (about 2.8 GB). On Colab it mounts Drive first, caches the zips in `MyDrive/HAM10000`, and unzips the images to fast local disk at `/content/HAM10000`. Off Colab, everything lands in `./HAM10000`.

3. Point `DATA_DIR` at the folder holding `HAM10000_metadata.csv` and the image folders. The code searches every sub-folder under `DATA_DIR`, so the image folder names do not matter:

   ```
   data/HAM10000/
       HAM10000_metadata.csv
       HAM10000_images_part_1/ISIC_0024306.jpg ...
       HAM10000_images_part_2/ISIC_0029306.jpg ...
   ```

4. Run the cells in order. A GPU is required for a practical run; a Colab T4 is enough, roughly 15 epochs per model. Per-epoch checkpoints are written to `CKPT_DIR` (on Colab, `MyDrive/HAM10000/checkpoints`), so a dropped session resumes instead of starting over. The notebook asserts that no lesion appears in two splits before training starts.

## Data

HAM10000, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions", Tschandl, Rosendahl and Kittler, *Scientific Data* 5, 180161 (2018): 10,015 dermoscopic images of 7,470 lesions in seven diagnostic classes.

- Official record: <https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T> (doi:10.7910/DVN/DBW86T)
- Kaggle mirror: "Skin Cancer MNIST: HAM10000"

The dataset is released under a Creative Commons Attribution-NonCommercial 4.0 International licence (per the Dataverse record's custom terms), so it is usable for research and coursework, not commercially. The images are deliberately excluded from this repository.

## Differences from the paper

| | Esteva et al. 2017 | This project |
| --- | --- | --- |
| Data | 129,450 clinical images, 2,032 diseases, 18 repositories plus Stanford Hospital, not public | HAM10000: 10,015 dermoscopic images, 7 classes, public |
| Image domain | Clinical photographs plus 3,374 dermoscopy images | Dermoscopy only |
| Output classes | 757 fine-grained training classes from a taxonomy partitioning algorithm | 7 HAM10000 diagnoses |
| Test data | Biopsy-proven, independent of training | Held-out slice of the same dataset |
| Human comparison | At least 21 board-certified dermatologists | None |
| Compute | Not comparable | One Colab GPU, 15 epochs per model |

The probability-summation step does transfer: summing the 7-class outputs into malignant vs benign reaches AUC 0.8343 without retraining, which is the role that step plays in the paper.

## References

- Esteva A., Kuprel B., Novoa R.A., Ko J., Swetter S.M., Blau H.M., Thrun S. Dermatologist-level classification of skin cancer with deep neural networks. *Nature* 542, 115-118 (2017). doi:10.1038/nature21056
- Tschandl P., Rosendahl C., Kittler H. The HAM10000 dataset. *Scientific Data* 5, 180161 (2018). doi:10.1038/sdata.2018.161
- Szegedy C. et al. Rethinking the Inception Architecture for Computer Vision. CVPR 2016 (Inception v3).

## Note on the notebook

The opening cell still carries the status line written before training ("not run or trained by its author"). The copy in this repo is the run that produced the results above, with all outputs saved; that status line was left untouched so the notebook stays the author's file rather than an edited one.
