# Nguồn dữ liệu và cách tải bằng tay

Cách nhanh nhất là dùng script, xem [README](../README.md#2-tải-dữ-liệu):

```bash
bash scripts/download_datasets.sh mnist acdc
```

Trang này dành cho khi script không chạy được. Tải từng file, giải nén vào đúng thư mục trong `dataset/` (nằm cạnh thư mục repo).

## Link tải và cấu trúc thư mục

| Thư mục trong `dataset/` | Link | Sau khi giải nén phải có |
|---|---|---|
| `mnist/` | `https://ossci-datasets.s3.amazonaws.com/mnist/` + `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz` | 4 file `.gz`, không giải nén |
| `oasis_2d_neurite/` | [neurite-oasis.2d.v1.0.tar](https://huggingface.co/datasets/DalcaLab/neurite-oasis/resolve/main/neurite-oasis.2d.v1.0.tar) | `OASIS_OAS1_*_MR1/` |
| `acdc/` | [Images.zip](https://huggingface.co/datasets/YongchengYAO/ACDC/resolve/main/Images.zip), [Masks.zip](https://huggingface.co/datasets/YongchengYAO/ACDC/resolve/main/Masks.zip) | `Images/`, `Masks/` |
| `sunnybrook/` | [Trang SourceForge](https://sourceforge.net/projects/cardiac-mr/files/): `DICOMPart1`–`3` và `ContoursPart1`–`3` | 6 thư mục `Sunnybrook Cardiac MR Database ...` |
| `learn2reg_lungct/` | [LungCT.zip](https://cloud.imi.uni-luebeck.de/s/o7LyCbJCie8fQ3B/download) | `LungCT/imagesTr/` |
| `learn2reg_oasis/` | [OASIS.zip](https://cloud.imi.uni-luebeck.de/s/xcZrLSQYtK68em8/download) | `OASIS/imagesTr/` |
| `learn2reg_abdomenctct/` | [AbdomenCTCT.zip](https://cloud.imi.uni-luebeck.de/s/32WaSRaTnFk2JeT/download) | `AbdomenCTCT/imagesTr/` |
| `learn2reg_nlst2023/` | [NLST2023.zip](https://cloud.imi.uni-luebeck.de/s/pERQBNyEFNLY8gR/download) | `NLST/imagesTr/` |
| `ixi/T1/`, `ixi/T2/` | [IXI-T1.tar](https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar), [IXI-T2.tar](https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T2.tar) | Các file `.nii.gz` |
| `tcia_breast_nact/` | NCI IDC, xem bên dưới | `UCSF-BR-*/` |

Nếu link Learn2Reg hỏng, lấy link mới ở [trang dataset của Learn2Reg](https://learn2reg.grand-challenge.org/Datasets/).

## Breast DCE-MRI

Bộ này (TCIA Breast-MRI-NACT-Pilot) tải qua NCI Imaging Data Commons bằng Python, không cần tài khoản. Chỉ lấy lần khám đầu của mỗi bệnh nhân. Chạy từ thư mục repo:

```bash
pip install idc-index pandas
```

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

## Điều khoản sử dụng

Mỗi bộ có giấy phép hoặc thỏa thuận riêng, và đa số yêu cầu trích dẫn. Hãy đọc điều khoản trên trang nguồn trước khi dùng, và không đăng lại ảnh gốc.
