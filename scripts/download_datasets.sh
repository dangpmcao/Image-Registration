#!/usr/bin/env bash
# Download every dataset the benchmark needs (about 24 GB) into one folder.
#
#   bash scripts/download_datasets.sh [/home/pmdcao/__HKU_SPACE__/optimization/dataset]
#
# The code expects the dataset folder to sit next to the repo:
#   <root>/Image-Registration   and   <root>/dataset
# Re-running is safe: a finished dataset is skipped (marker file .done_<name>), and a
# partial download resumes.
# Needs curl (or aria2c, faster), unzip, tar, python3.
set -euo pipefail

DEST=${1:-/home/pmdcao/__HKU_SPACE__/optimization/dataset}
mkdir -p "$DEST"
DEST=$(cd "$DEST" && pwd)
echo "Downloading into $DEST"

fetch() {  # fetch <url> <output file>
  local url=$1 out=$2
  if command -v aria2c >/dev/null; then
    aria2c -x 8 -s 8 -c --auto-file-renaming=false --allow-overwrite=true \
      -d "$(dirname "$out")" -o "$(basename "$out")" "$url"
  else
    curl -L --fail --retry 5 --retry-delay 10 -C - -o "$out" "$url"
  fi
}

begin() {  # begin <folder>: returns 1 if already finished
  mkdir -p "$DEST/$1"
  if [[ -f "$DEST/.done_$1" ]]; then echo "== $1: already done, skip"; return 1; fi
  echo "== $1"
}
finish() { touch "$DEST/.done_$1"; echo "== $1: done"; }

# 1. MNIST (kept as .gz; the loader reads them directly)
if begin mnist; then
  for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    [[ -s "$DEST/mnist/$f.gz" ]] || fetch "https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz" "$DEST/mnist/$f.gz"
  done
  finish mnist
fi

# 2. OASIS 2D (neurite)  ->  oasis_2d_neurite/OASIS_OAS1_xxxx_MR1/slice_*.nii.gz
if begin oasis_2d_neurite; then
  fetch https://huggingface.co/datasets/DalcaLab/neurite-oasis/resolve/main/neurite-oasis.2d.v1.0.tar \
        "$DEST/oasis_2d_neurite/oasis2d.tar"
  tar -xf "$DEST/oasis_2d_neurite/oasis2d.tar" -C "$DEST/oasis_2d_neurite"
  rm "$DEST/oasis_2d_neurite/oasis2d.tar"
  finish oasis_2d_neurite
fi

# 3. ACDC (ED/ES frames)  ->  acdc/Images, acdc/Masks
if begin acdc; then
  for z in Images Masks; do
    fetch "https://huggingface.co/datasets/YongchengYAO/ACDC/resolve/main/$z.zip" "$DEST/acdc/$z.zip"
    unzip -q -o "$DEST/acdc/$z.zip" -d "$DEST/acdc"
    rm "$DEST/acdc/$z.zip"
  done
  finish acdc
fi

# 4. Sunnybrook cardiac MR  ->  sunnybrook/Sunnybrook Cardiac MR Database {DICOM,Contours}Part{1,2,3}/
if begin sunnybrook; then
  for kind in DICOM Contours; do
    for part in 1 2 3; do
      name="Sunnybrook Cardiac MR Database ${kind}Part${part}"
      fetch "https://downloads.sourceforge.net/project/cardiac-mr/${name// /%20}.zip" "$DEST/sunnybrook/${kind}${part}.zip"
      unzip -q -o "$DEST/sunnybrook/${kind}${part}.zip" -d "$DEST/sunnybrook"
      rm "$DEST/sunnybrook/${kind}${part}.zip"
    done
  done
  rm -rf "$DEST/sunnybrook/__MACOSX"
  finish sunnybrook
fi

# 5. Learn2Reg  ->  learn2reg_<name>/<Name>/imagesTr ...
l2r() {  # l2r <folder> <share id>
  if begin "$1"; then
    fetch "https://cloud.imi.uni-luebeck.de/s/$2/download" "$DEST/$1/data.zip"
    unzip -q -o "$DEST/$1/data.zip" -d "$DEST/$1"
    rm "$DEST/$1/data.zip"
    finish "$1"
  fi
}
l2r learn2reg_lungct       o7LyCbJCie8fQ3B   # 0.5 GB
l2r learn2reg_oasis        xcZrLSQYtK68em8   # 1.3 GB
l2r learn2reg_abdomenctct  32WaSRaTnFk2JeT   # 1 GB
l2r learn2reg_nlst2023     pERQBNyEFNLY8gR   # 11.7 GB

# 6. IXI T1 + T2  ->  ixi/T1/*.nii.gz, ixi/T2/*.nii.gz
if begin ixi; then
  for m in T1 T2; do
    mkdir -p "$DEST/ixi/$m"
    fetch "http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-$m.tar" "$DEST/ixi/IXI-$m.tar"
    tar -xf "$DEST/ixi/IXI-$m.tar" -C "$DEST/ixi/$m"
    rm "$DEST/ixi/IXI-$m.tar"
  done
  finish ixi
fi

# 7. TCIA Breast-MRI-NACT-Pilot, baseline visit only (~1.2 GB), via NCI IDC (no account)
if begin tcia_breast_nact; then
  VENV="$DEST/.idc_venv"
  [[ -x "$VENV/bin/python" ]] || python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip idc-index pandas
  "$VENV/bin/python" - "$DEST/tcia_breast_nact" <<'PY'
import sys
from idc_index import IDCClient
out = sys.argv[1]
c = IDCClient()
df = c.sql_query("""SELECT PatientID, StudyDate, SeriesInstanceUID, SeriesDescription,
                           Modality, instanceCount, series_size_MB
                    FROM index WHERE collection_id = 'breast_mri_nact_pilot'""")
import pandas as pd
df['instanceCount'] = pd.to_numeric(df.instanceCount, errors='coerce').fillna(0)
df['series_size_MB'] = pd.to_numeric(df.series_size_MB, errors='coerce').fillna(0)
df['SeriesDescription'] = df.SeriesDescription.fillna('').astype(str)
df['StudyDate'] = df.StudyDate.astype(str)
print(f"{len(df)} series in collection, {df.PatientID.nunique()} patients")
d = df[df.StudyDate == df.groupby('PatientID').StudyDate.transform('min')]   # baseline visit
dce = d[(d.Modality == 'MR') & (d.instanceCount >= 150) & ~d.SeriesDescription.str.contains(':', regex=False)]
seg = d[(d.Modality == 'SEG') & d.PatientID.isin(dce.PatientID)]
sel = pd.concat([dce, seg])
size = float(sel.series_size_MB.sum())
print(f"{len(dce)} DCE + {len(seg)} SEG series, {size:.0f} MB")
assert 0 < size < 5000, "selection looks wrong (expected about 1.2 GB); aborting"
c.download_from_selection(downloadDir=out, seriesInstanceUID=list(sel.SeriesInstanceUID),
                          dirTemplate='%PatientID/%Modality_%SeriesInstanceUID')
PY
  finish tcia_breast_nact
fi

# Quick check (counts on the reference copy in brackets)
echo
echo "== Check"
count() { ls "$DEST/$1" 2>/dev/null | wc -l; }
printf '%-45s %6s  [%s]\n' \
  mnist                                   "$(count mnist)"                                   "4" \
  oasis_2d_neurite                        "$(count oasis_2d_neurite)"                        "419" \
  acdc/Images                             "$(count acdc/Images)"                             "300" \
  acdc/Masks                              "$(count acdc/Masks)"                              "300" \
  sunnybrook                              "$(count sunnybrook)"                              "6 folders" \
  learn2reg_lungct/LungCT/imagesTr        "$(count learn2reg_lungct/LungCT/imagesTr)"        "40" \
  learn2reg_oasis/OASIS/imagesTr          "$(count learn2reg_oasis/OASIS/imagesTr)"          "414" \
  learn2reg_abdomenctct/AbdomenCTCT/imagesTr "$(count learn2reg_abdomenctct/AbdomenCTCT/imagesTr)" "30" \
  learn2reg_nlst2023/NLST/imagesTr        "$(count learn2reg_nlst2023/NLST/imagesTr)"        "420" \
  ixi/T1                                  "$(count ixi/T1)"                                  "581" \
  ixi/T2                                  "$(count ixi/T2)"                                  "578" \
  tcia_breast_nact                        "$(count tcia_breast_nact)"                        "~63"
du -sh "$DEST"
