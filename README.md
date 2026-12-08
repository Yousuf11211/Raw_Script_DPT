# 🔬 Raw_Script_DPT — Network Flow Classification Research

> **Training data, model comparisons, and explainable intrusion detection**
>
> How much does a detector improve when its training data includes traffic from the environment where it will be used? This project studies that question with historical and lab-captured flows.

![Research Python](https://img.shields.io/badge/research_Python-3.12-blue.svg)
![Classifier](https://img.shields.io/badge/classifier-XGBoost-green.svg)
![Features](https://img.shields.io/badge/flow_features-120-orange.svg)
![Experiments](https://img.shields.io/badge/comparative_runs-A%E2%80%93F-lightgrey.svg)

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Experiments and models](#-experiments-and-models)
- [Installation](#-installation)
- [Essential commands](#-essential-commands)
- [Usage and results](#-usage-and-results)
- [Evaluation limits](#-evaluation-limits)
- [IDS integration](#-ids-integration)
- [Technology stack](#-technology-stack)
- [Educational value](#-educational-value)
- [Contributing](#-contributing)
- [License](#-license)
- [Disclaimer](#-disclaimer)
- [Acknowledgments](#-acknowledgments)
- [Contact and support](#-contact-and-support)
- [Additional resources](#-additional-resources)

---

## 🎯 Overview

Raw_Script_DPT is an offline research workspace for preparing network-flow CSVs, training classifiers, and evaluating their predictions on separate captures. Start with the saved comparisons to explore the findings without installing packages or obtaining the large source datasets. [Full-test comparison](Experiments_Matched/full_test_comparison.csv) · [Shared-class comparison](Experiments_Matched/shared_class_comparison.csv)

The repository contains two related lines of work. Experiments A–F compare training populations and classifier designs. A separate grouped 80/20 training workflow produces the binary and multiclass model pair used by the IDS application.

---

## ✨ Features

- **Flow preparation** profiles missing and mixed values, normalizes labels, checks duplicates, and splits or balances labeled data.
- **Model comparisons** evaluate a flat classifier alongside a cascade that first detects an attack and then predicts its category.
- **Matched training populations** let readers compare historical and lab examples while holding the number of rows per training class fixed.
- **Explanation and scaling studies** report local and global SHAP contributions, gate errors, throughput, and batch latency.

---

## 🏗️ Architecture

```text
Historical and lab flow CSVs + ordered feature list
  ├─ A–D comparison → trained models, predictions and data audits
  │                    └─ E/F matched replacement → paired comparisons
  ├─ saved comparison models + evaluation flows → SHAP and CPU benchmarks
  └─ grouped 80/20 training → final model pair → UBJ export → IDS worker
```

Preparation utilities live in `data_analysis/`, `data_cleaning/`, and `data_processing/`. The experiment drivers are at the repository root. Each study writes its own configuration, predictions, or report files.

---

## 🧪 Experiments and Models

| Runs | Training population | Models and comparison |
| --- | --- | --- |
| A / B | 400,000 historical rows | A is flat. B uses a binary gate followed by an attack classifier. |
| C / D | The same historical rows plus 200,000 lab rows | C is flat and D is two-stage. The added data extends attack-label coverage from 13 to 15. |
| E / F | 400,000 rows with 4,621 historical examples replaced by lab examples of the same classes | E is flat and F is two-stage. The original per-class counts are preserved. |
| Final IDS pair | Combined master data and a grouped split of created flows | A separate binary and multiclass fit feeds the model export workflow. |

The ordered 120-feature list is shared by both stages of the final detector. The flat models also learn a benign class. In a cascade, any row classified as benign by the gate ends its journey there. [Feature order](features_used.json) · [Matched training composition](Experiments_Matched/training_composition.csv)

---

## 🚀 Installation

1. **Open the repository.** The saved metrics and figures can be read directly after cloning.

   ```bash
   git clone https://github.com/Yousuf11211/Raw_Script_DPT.git
   cd Raw_Script_DPT
   ```

2. **For computation, create an environment.** The recorded A–D run used Python 3.12.10 and XGBoost 2.1.4. The following PowerShell commands install the repository's base requirements. The file declares version ranges. Use the recorded versions when comparing reruns. [Run configuration](Experiments/run_configuration.json)

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. **Install extras for the chosen study.** The explanation driver also imports SHAP and SciPy. The scalability driver imports psutil. Their recorded environments are available alongside the results. [Explanation configuration](Explainability_Analysis/analysis_configuration.json) · [Benchmark environment](Scalability_Evaluation/environment.json)

   ```powershell
   python -m pip install shap scipy psutil
   ```

4. **Supply the training data for a rerun.** The A–D defaults expect `IDS2018/`, `Created_Data/`, and `Final_Test_Data/` under the project root. These local CSV directories are excluded from Git. Obtain the matching inputs and compare them with the recorded file audit before interpreting differences. [Input file audit](Experiments/input_file_audit.json)

---

## 🔧 Essential Commands

Run from the repository root. This first command prints the options without loading the datasets.

```powershell
python run_four_experiments.py --help
```

With the source CSVs in place, train A–D in a **new** output directory. The driver refuses an existing destination and checks for train/test overlap by default.

```powershell
python run_four_experiments.py --output Experiments_local
```

The CPU benchmark compares C and D. To inspect workload sizes, attack prevalence, and output options, run the following command.

```powershell
python run_scalability_benchmark.py --help
```

For a benchmark rerun, supply the evaluation CSVs and choose a fresh destination with `--output`. In a working copy, each Experiment D stage directory must contain the names the loader expects. In `binary_gatekeeper/`, copy `binary.ubj` to `model.ubj` and `binary_label_mapping.json` to `label_mapping.json`. In `multiclass_attack_model/`, use copies of `multiclass.ubj` and `multiclass_label_mapping.json` under those same generic names. The loader verifies each model against its training hash.

The E/F and SHAP drivers read specific prior outputs and use fixed destination names. Use a separate working copy with their expected inputs and an unused destination when rerunning them. Check paths in older scripts before execution, especially `80_20xgboost.py`, which can write labels back to source CSVs.

---

## 📊 Usage and Results

1. **Choose the comparison.** For flat versus two-stage detection with the same training population, compare A with B, C with D, or E with F. For training-source effects at fixed size, compare A with E or B with F.
2. **Read the same endpoint for both runs.** The full test contains 68,765 flows. The shared-class test contains 228 benign, SSH brute-force, and Slowloris flows. It isolates labels available to every model.
3. **Inspect the differences by class.** On the shared-class test, matched replacement raised flat-model macro F1 from 0.2912 to 0.7000. For the cascade, macro F1 rose from 0.2299 to 0.6946 while accuracy fell from 52.63% to 48.25%. Open the class counts to see which predictions changed. [Shared-class results](Experiments_Matched/shared_class_comparison.csv) · [Per-class comparison](Experiments_Matched/per_class_comparison.csv)
4. **Follow a prediction or a performance question.** The local SHAP examples identify the features contributing to each stage. The benchmark summary records how inference cost varies with workload size and attack prevalence. [Local case summary](Explainability_Analysis/Local_SHAP/local_case_summary.csv) · [Benchmark summary](Scalability_Evaluation/benchmark_summary.csv)

---

## 🔍 Evaluation Limits

PortScan accounts for 65,537 of the 68,765 full-test flows. A high aggregate accuracy can therefore coexist with low recall on a rarer family. C/D also change training size, class coverage, and source environment together. E/F preserve size and class counts but reuse the previously examined holdout. Read their results as a follow-up experiment. [Test composition](Scalability_Evaluation/environment.json) · [E/F configuration](Experiments_Matched/run_configuration.json)

---

## 🔗 IDS Integration

The grouped training workflow saves XGBoost models under the local `outputs/Model_XGBoost/retrained_created_80_20/` directory. The conversion script writes `binary.ubj` and `multiclass.ubj` under `converted_ubj/`. Check its configured source path before use. The IDS worker loads the released pair with the ordered features, matching label maps, and attack policy. File transfer is a separate release step. [Training script](80_20xgboost.py) · [UBJ conversion](Json_to_ubj.py) · [IDS repository](https://github.com/Yousuf11211/IDS)

---

## 🛠️ Technology Stack

| Task | Tools |
| --- | --- |
| Flow preparation and sampling | Python, pandas, NumPy, scikit-learn, imbalanced-learn |
| Training and analysis | XGBoost, scikit-learn, SciPy, SHAP |
| Figures and benchmarks | Matplotlib, seaborn, psutil |

---

## 📚 Educational Value

Use the C/D pair to trace where the binary gate saves computation and where a missed attack prevents family classification. Use A/E to study whether replacing examples within the same classes changes recall. Both exercises can use the saved tables.

---

## 🤝 Contributing

For a new experiment, record the input manifest, feature order, training composition, seed, and scoring subset. Write reruns to a fresh output directory and include per-class counts with aggregate metrics so reviewers can compare like-for-like results.

---

## 📄 License

The repository has no top-level license file. Confirm reuse terms with the maintainer and the relevant dataset providers.

---

## ⚠️ Disclaimer

The saved scores describe specific captures, label sets, and splits. Use a separately collected holdout to assess performance in another network.

---

## 🙏 Acknowledgments

The experiments use the XGBoost and scikit-learn projects for modeling and SHAP for feature attribution. The saved manifests and reports document the contributions of historical and lab data to each run.

---

## 📞 Contact and Support

For questions about reproducing a result, include the experiment letter, subset, and relevant configuration file. [Email the maintainer](mailto:yousuffuddin2003@gmail.com)

---

## 📎 Additional Resources

- [A–D data integrity report](Experiments/data_integrity_report.json)
- [All six experiments](Experiments_Matched/all_six_experiments_comparison.csv)
- [SHAP additivity checks](Explainability_Analysis/shap_additivity_audit.csv)
- [Base Python requirements](requirements.txt)

---

<div align="center">

**Raw_Script_DPT · Network flow classification research**

</div>
