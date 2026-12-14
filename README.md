# jigsaws-skill

Surgical skill assessment from da Vinci robot kinematics (JIGSAWS dataset), with leak-free leave-one-surgeon-out (LOUO) validation, nested CV and surgeon-level bootstrap CIs. Compares LOUO vs LOSO to quantify how much published results are inflated by leakage.

Data: JIGSAWS (JHU/ISI), academic use only, request at https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/ . The dataset is NOT committed to this repo.

## Data and citation

This project uses the JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS), released by Johns Hopkins University and Intuitive Surgical for academic, non-commercial research. The data is not redistributed here; request it from the [JIGSAWS website](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/) and place the extracted folders in `data/`.

If you use this code or the data, please cite the dataset authors:

- Y. Gao, S. S. Vedula, C. E. Reiley, N. Ahmidi, B. Varadarajan, H. C. Lin, L. Tao, L. Zappella, B. Béjar, D. D. Yuh, C. C. G. Chen, R. Vidal, S. Khudanpur, G. D. Hager. "The JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS): A Surgical Activity Dataset for Human Motion Modeling." MICCAI Workshop: Modeling and Monitoring of Computer Assisted Interventions (M2CAI), 2014. [Paper](https://cs.jhu.edu/~los/jigsaws/dwnld/JIGSAWS.pdf)
- N. Ahmidi, L. Tao, S. Sefati, Y. Gao, C. Lea, B. Béjar Haro, L. Zappella, S. Khudanpur, R. Vidal, G. D. Hager. "A Dataset and Benchmarks for Segmentation and Recognition of Gestures in Robotic Surgery." IEEE Transactions on Biomedical Engineering, 64(9), 2017.

BibTeX entries are available on the [JIGSAWS website](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/).

## Baseline

Results and interpretation: [results/baseline.md](results/baseline.md).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest
.venv/bin/python scripts/run_baseline.py
```
