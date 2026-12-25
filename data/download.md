# Manual data download

The easiest way is the download script (see the [README](../README.md#2-download-data)):

```bash
bash scripts/download_datasets.sh all
```

To download only some datasets, replace `all` with their names, for example `mnist acdc`.

Use this page only if the script does not work:

1. Create a `dataset/` folder next to the repo folder, not inside it.
2. Find your dataset in the table and download its files.
3. Unpack them into the folder named in the first column.
4. Check that the folder contains what the last column shows.

## Links and folders

| Folder in `dataset/` | Download | What the folder should contain |
|---|---|---|
| `mnist/` | [Training images](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz), [training labels](https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz), [test images](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz), [test labels](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz) | The 4 `.gz` files. Do not unpack them |
| `oasis_2d_neurite/` | [neurite-oasis.2d.v1.0.tar](https://huggingface.co/datasets/DalcaLab/neurite-oasis/resolve/main/neurite-oasis.2d.v1.0.tar) | `OASIS_OAS1_*_MR1/` |
| `acdc/` | [Images.zip](https://huggingface.co/datasets/YongchengYAO/ACDC/resolve/main/Images.zip), [Masks.zip](https://huggingface.co/datasets/YongchengYAO/ACDC/resolve/main/Masks.zip) | `Images/`, `Masks/` |
| `sunnybrook/` | [SourceForge page](https://sourceforge.net/projects/cardiac-mr/files/): `DICOMPart1`–`3` and `ContoursPart1`–`3` | 6 folders named `Sunnybrook Cardiac MR Database ...` |
| `learn2reg_lungct/` | [LungCT.zip](https://cloud.imi.uni-luebeck.de/s/o7LyCbJCie8fQ3B/download) | `LungCT/imagesTr/` |
| `learn2reg_oasis/` | [OASIS.zip](https://cloud.imi.uni-luebeck.de/s/xcZrLSQYtK68em8/download) | `OASIS/imagesTr/` |
| `learn2reg_abdomenctct/` | [AbdomenCTCT.zip](https://cloud.imi.uni-luebeck.de/s/32WaSRaTnFk2JeT/download) | `AbdomenCTCT/imagesTr/` |
| `learn2reg_nlst2023/` | [NLST2023.zip](https://cloud.imi.uni-luebeck.de/s/pERQBNyEFNLY8gR/download) | `NLST/imagesTr/` |
| `ixi/T1/`, `ixi/T2/` | [IXI-T1.tar](https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar), [IXI-T2.tar](https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T2.tar) | The `.nii.gz` files, T1 and T2 in separate folders |
| `tcia_breast_nact/` | See [Breast DCE-MRI](#breast-dce-mri) below | `UCSF-BR-*/` |

If a Learn2Reg link no longer works, look for the new one on the [Learn2Reg dataset page](https://learn2reg.grand-challenge.org/Datasets/).

## Breast DCE-MRI

This dataset (TCIA Breast-MRI-NACT-Pilot) is downloaded with Python from NCI Imaging Data Commons. No account is needed. Only the first visit of each patient is used, about 2.6 GB in total.

**Step 1.** Install the download tool:

```bash
python -m pip install idc-index pandas
```

**Step 2.** Save the code below as `download_breast.py` in the repo folder.

```python
from idc_index import IDCClient

client = IDCClient()
df = client.sql_query("""SELECT PatientID, StudyDate, SeriesInstanceUID, SeriesDescription, Modality, instanceCount
                         FROM index WHERE collection_id = 'breast_mri_nact_pilot'""")
df["instanceCount"] = df.instanceCount.astype(int)
df["SeriesDescription"] = df.SeriesDescription.fillna("").astype(str)
first = df[df.StudyDate == df.groupby("PatientID").StudyDate.transform("min")]
dce = first[(first.Modality == "MR") & (first.instanceCount >= 150)
            & ~first.SeriesDescription.str.contains(":", regex=False)]
seg = first[(first.Modality == "SEG") & first.PatientID.isin(dce.PatientID)]
client.download_from_selection(downloadDir="../dataset/tcia_breast_nact",
                               seriesInstanceUID=list(dce.SeriesInstanceUID) + list(seg.SeriesInstanceUID),
                               dirTemplate="%PatientID/%Modality_%SeriesInstanceUID")
```

**Step 3.** Run it from the repo folder:

```bash
python download_breast.py
```

## Terms of use

Each dataset has its own license or agreement, and most ask you to cite them. Read the terms on the source website before using the data, and do not repost the original images.
