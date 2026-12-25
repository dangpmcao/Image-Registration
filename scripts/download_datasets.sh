#!/usr/bin/env bash
# Download the benchmark datasets into ../dataset, next to the repo folder.
#
#   bash scripts/download_datasets.sh mnist acdc      (only these)
#   bash scripts/download_datasets.sh all             (everything, about 27 GB)
#   DEST=/path/to/dataset bash scripts/download_datasets.sh mnist
#
# Names: mnist oasis_2d acdc sunnybrook lungct oasis_3d abdomenctct nlst2023 ixi tcia_breast_nact
# (sunnybrook also serves sunnybrook_2d). The code reads ../dataset; with another DEST, link or
# move the folder there afterwards.
# Rerunning is safe: finished datasets are skipped and partial downloads resume.
# Needs curl (or aria2c, faster), unzip and tar; tcia_breast_nact also needs Python.
# On Windows run it in Git Bash.
set -euo pipefail
cd "$(dirname "$0")/.."

NAMES="mnist oasis_2d acdc sunnybrook lungct oasis_3d abdomenctct nlst2023 ixi tcia_breast_nact"
if [[ $# -eq 0 ]]; then
  echo "Usage: bash scripts/download_datasets.sh all | <name> [<name> ...]"; echo "Names: $NAMES"; exit 1
fi
WANTED=" $* "
[[ $1 == all ]] && WANTED=" $NAMES "
for name in $WANTED; do
  [[ " $NAMES " == *" $name "* ]] || { echo "Unknown dataset: $name"; echo "Names: $NAMES"; exit 1; }
done

DEST=${DEST:-../dataset}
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

begin() {  # begin <folder> <name>: returns 1 if not requested or already finished
  [[ $WANTED == *" $2 "* ]] || return 1
  mkdir -p "$DEST/$1"
  if [[ -f "$DEST/.done_$1" ]]; then echo "== $1: already done, skip"; return 1; fi
  echo "== $1"
}
finish() { touch "$DEST/.done_$1"; echo "== $1: done"; }

# 1. MNIST (kept as .gz; the loader reads them directly)
if begin mnist mnist; then
  for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    [[ -s "$DEST/mnist/$f.gz" ]] || fetch "https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz" "$DEST/mnist/$f.gz"
  done
  finish mnist
fi

# 2. OASIS 2D (neurite)  ->  oasis_2d_neurite/OASIS_OAS1_xxxx_MR1/slice_*.nii.gz
if begin oasis_2d_neurite oasis_2d; then
  fetch https://huggingface.co/datasets/DalcaLab/neurite-oasis/resolve/main/neurite-oasis.2d.v1.0.tar \
        "$DEST/oasis_2d_neurite/oasis2d.tar"
  tar -xf "$DEST/oasis_2d_neurite/oasis2d.tar" -C "$DEST/oasis_2d_neurite"
  rm "$DEST/oasis_2d_neurite/oasis2d.tar"
  finish oasis_2d_neurite
fi

# 3. ACDC (ED/ES frames)  ->  acdc/Images, acdc/Masks
if begin acdc acdc; then
  for z in Images Masks; do
    fetch "https://huggingface.co/datasets/YongchengYAO/ACDC/resolve/main/$z.zip" "$DEST/acdc/$z.zip"
    unzip -q -o "$DEST/acdc/$z.zip" -d "$DEST/acdc"
    rm "$DEST/acdc/$z.zip"
  done
  finish acdc
fi

# 4. Sunnybrook cardiac MR  ->  sunnybrook/Sunnybrook Cardiac MR Database {DICOM,Contours}Part{1,2,3}/
if begin sunnybrook sunnybrook; then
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
l2r() {  # l2r <name> <folder> <share id>
  if begin "$2" "$1"; then
    fetch "https://cloud.imi.uni-luebeck.de/s/$3/download" "$DEST/$2/data.zip"
    unzip -q -o "$DEST/$2/data.zip" -d "$DEST/$2"
    rm "$DEST/$2/data.zip"
    finish "$2"
  fi
}
l2r lungct       learn2reg_lungct       o7LyCbJCie8fQ3B   # 0.5 GB
l2r oasis_3d     learn2reg_oasis        xcZrLSQYtK68em8   # 1.3 GB
l2r abdomenctct  learn2reg_abdomenctct  32WaSRaTnFk2JeT   # 1 GB
l2r nlst2023     learn2reg_nlst2023     pERQBNyEFNLY8gR   # 11.7 GB

# 6. IXI T1 + T2  ->  ixi/T1/*.nii.gz, ixi/T2/*.nii.gz
if begin ixi ixi; then
  for m in T1 T2; do
    mkdir -p "$DEST/ixi/$m"
    fetch "http://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-$m.tar" "$DEST/ixi/IXI-$m.tar"
    tar -xf "$DEST/ixi/IXI-$m.tar" -C "$DEST/ixi/$m"
    rm "$DEST/ixi/IXI-$m.tar"
  done
  finish ixi
fi

# 7. TCIA Breast-MRI-NACT-Pilot, baseline visit only (about 2.6 GB), via NCI IDC (no account)
if begin tcia_breast_nact tcia_breast_nact; then
  VENV="$DEST/.idc_venv"
  if [[ -z ${PYTHON:-} ]]; then
    for candidate in python3 python; do "$candidate" -c "" 2>/dev/null && PYTHON=$candidate && break; done
  fi
  [[ -d "$VENV" ]] || "${PYTHON:?no working Python found}" -m venv "$VENV"
  VENV_PYTHON="$VENV/bin/python"
  [[ -x "$VENV_PYTHON" ]] || VENV_PYTHON="$VENV/Scripts/python.exe"
  "$VENV_PYTHON" -m pip install -q idc-index pandas
  "$VENV_PYTHON" - "$DEST/tcia_breast_nact" <<'PY'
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
assert 0 < size < 5000, "selection looks wrong (expected about 2.6 GB); aborting"
c.download_from_selection(downloadDir=out, seriesInstanceUID=list(sel.SeriesInstanceUID),
                          dirTemplate='%PatientID/%Modality_%SeriesInstanceUID')
PY
  finish tcia_breast_nact
fi

# File counts, with the expected number in brackets
echo
echo "== Check"
check() {  # check <name> <folder> <expected>
  [[ $WANTED == *" $1 "* ]] || return 0
  printf '%-45s %6s  [%s]\n' "$2" "$(find "$DEST/$2" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l)" "$3"
}
check mnist            mnist                                    4
check oasis_2d         oasis_2d_neurite                         419
check acdc             acdc/Images                              300
check acdc             acdc/Masks                               300
check sunnybrook       sunnybrook                               6
check lungct           learn2reg_lungct/LungCT/imagesTr         40
check oasis_3d         learn2reg_oasis/OASIS/imagesTr           414
check abdomenctct      learn2reg_abdomenctct/AbdomenCTCT/imagesTr 30
check nlst2023         learn2reg_nlst2023/NLST/imagesTr         420
check ixi              ixi/T1                                   581
check ixi              ixi/T2                                   578
check tcia_breast_nact tcia_breast_nact                         63
