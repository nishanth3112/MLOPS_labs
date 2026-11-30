# MLOps Lab 5 — Knowledge Distillation on Fashion-MNIST

## Overview

*Knowledge distillation* (Hinton et al., 2015) compresses a model by training a small **student** network to reproduce both the ground-truth labels and the softened output distribution of a larger, already trained **teacher**. This lab trains a teacher CNN, a student CNN trained from scratch, and distilled students on **Fashion-MNIST**. It then compares them on three things:

- **predictive quality** on the held-out test set
- **compression**: parameters, weight bytes and file size
- **CPU inference efficiency**: latency and throughput

Fashion-MNIST replaces the reference lab's Cats vs Dogs. Its ten classes include several visually similar garments (Shirt, T-shirt/top, Pullover, Coat), so the teacher's soft targets carry meaningful information about how classes relate. Its small 28 × 28 images also make a fully reproducible CPU-only study with a held-out test set practical.

Everything is in one executed notebook, [`Knowledge_Distillation.ipynb`](Knowledge_Distillation.ipynb).

## Instructor Reference and Modifications

Reference lab: [raminmohammadi/MLOps — Knowledge Distillation](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Model_Development/Knowledge_Distiltion), based on the Keras example [*Knowledge Distillation*](https://keras.io/examples/vision/knowledge_distillation/).

| Aspect | Reference lab | This lab |
|---|---|---|
| Dataset | Cats vs Dogs (`tensorflow_datasets`) | Fashion-MNIST (`tf.keras.datasets`) |
| Images / classes | RGB resized to 224 × 224, 2 classes | 28 × 28 grayscale, 10 classes |
| Data split | Sequential 80 / 10 / 10 slices of the training split | Stratified 54,000 / 6,000 train / validation split; the official 10,000-image test set is kept untouched |
| Teacher | 4 conv layers + dropout + Dense(512) | 3 conv blocks with BatchNorm + Dense(128) + Dropout(0.3); 897,802 parameters |
| Student | 1 conv layer + Flatten + Dense | 2 conv layers + global average pooling + Dense(32); 6,186 parameters |
| Distillation | Custom `Distiller`, α = 0.05, T = 5 | Keras 3 `Distiller` with log-softmax KL, T² scaling, frozen teacher and 17 unit-style smoke tests; T = 3, α = 0.3 |
| Hyperparameter study | None | Ten (T, α) configurations with a validation-based selection rule fixed in advance |
| Reproducibility | Separate seeds | One seed, deterministic TF ops, shared initial student weights, identical batch order, re-runnable validation suites (202 executable checks) |
| Evaluation | Accuracy on test batches | Test accuracy, macro and weighted precision/recall/F1, cross-entropy, confusion matrices, per-class and paired analysis |
| Compression | Trainable parameter ratio | Parameters, weight bytes and real inference-only `.keras` file sizes |
| Latency / throughput | Not measured | CPU p50/p95/p99 single-image latency and throughput at batch sizes 1–128 |
| Statistics | None | Paired bootstrap 95 % confidence interval for the accuracy difference |

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Xiao et al., 2017) consists of 28 × 28 grayscale images of clothing in **10 balanced classes**.

- **Train:** 54,000 images. **Validation:** 6,000 images, taken as a stratified 10 % of the official training set (`random_state=42`). **Test:** the official 10,000 images, used only once, in the final evaluation.
- Pixels are scaled to [0, 1] as `float32` with shape `(28, 28, 1)`, and labels are integer class IDs.
- `tf.data` pipelines are deterministic: only the training set is shuffled, with a fixed seed, so every student sees batches in the same order.

![Sample training images](results/dataset_samples.png)
![Class distribution](results/class_distribution.png)

## Methodology

```mermaid
flowchart LR
    A[Fashion-MNIST<br/>load + preprocess] --> B[Train teacher CNN]
    A --> C[Train scratch student]
    B --> D[Knowledge distillation<br/>frozen teacher]
    C -. same initial weights .-> D
    D --> E[10 T / alpha configurations]
    E --> F[Select best on validation]
    F --> G[One-time test evaluation]
    G --> H[Compression + CPU latency<br/>and throughput benchmarks]
```

1. Load and preprocess the data, then run 40 data-validation checks.
2. Train the teacher for 10 epochs.
3. Train the scratch student for 10 epochs. Its initial weights are saved first.
4. Distil a student from the same initial weights with T = 3, α = 0.3 (Phase 3).
5. Run nine further (T, α) configurations (Phase 4).
6. Select the best configuration on validation accuracy.
7. Evaluate all four models once on the test set.
8. Benchmark compression and CPU inference.

**Distillation loss:**

```
total loss = α · CE(y, softmax(z_s)) + (1 − α) · T² · KL( softmax(z_t / T) ‖ softmax(z_s / T) )
```

- **α** is the weight on the hard-label cross-entropy.
- **T** is the temperature that softens the teacher's ($z_t$) and student's ($z_s$) logits.
- **T²** keeps the soft-target gradients on a comparable scale as T changes.
- The **teacher is frozen**: it runs with `trainable=False` and `training=False` behind `tf.stop_gradient`, so only the student's variables are updated. Checks confirm that all teacher weights and BatchNorm statistics are unchanged after every run.

## Model Architectures

| Model | Layers | Parameters |
|---|---|---|
| Teacher | 3 × [Conv2D (32 → 64 → 128) + BatchNorm + ReLU], max-pooling after the first two blocks, Flatten → Dense(128, ReLU) → Dropout(0.3) → Dense(10) | 897,802 (448 non-trainable BatchNorm statistics) |
| Student | Conv2D(16) → MaxPool → Conv2D(32) → MaxPool → GlobalAveragePooling → Dense(32, ReLU) → Dense(10) | 6,186 |

Both models output **raw logits**, as temperature scaling needs. The student has **145.1× fewer parameters** than the teacher, a **99.31 % reduction**.

## Experimental Design

Controls shared by every student:

- the same architecture and the same initial weights (`student_initial.weights.h5`)
- the same training and validation data and the same deterministic batch order
- a new Adam optimizer with learning rate 0.001, batch size 128
- exactly 10 epochs with no early stopping, seed 42
- the same frozen epoch-10 teacher

**Selection rule (fixed before any Phase 4 run):** highest final (epoch 10) validation accuracy, then the lowest validation hard-label cross-entropy, then plan order. The test set was not used.

| Experiment | T | α | Final val accuracy | Val hard-label CE | Δ vs scratch (78.32 %) |
|---|---|---|---|---|---|
| `kd_t3_a03` (**original**) | 3 | 0.3 | 76.22 % | 0.7872 | −2.10 pp |
| `kd_t1_a03` (**selected**) | 1 | 0.3 | **78.82 %** | 0.5800 | +0.50 pp |
| `kd_t5_a03` | 5 | 0.3 | 73.85 % | 0.9556 | −4.47 pp |
| `kd_t10_a03` | 10 | 0.3 | 71.38 % | 1.0677 | −6.93 pp |
| `kd_t3_a05` | 3 | 0.5 | 76.58 % | 0.7471 | −1.73 pp |
| `kd_t3_a07` | 3 | 0.7 | 77.23 % | 0.6723 | −1.08 pp |
| `kd_t3_a09` | 3 | 0.9 | 77.42 % | 0.6320 | −0.90 pp |
| `kd_t1_a07` | 1 | 0.7 | 78.68 % | 0.5892 | +0.37 pp |
| `kd_t5_a07` | 5 | 0.7 | 75.50 % | 0.7974 | −2.82 pp |
| `kd_t10_a07` | 10 | 0.7 | 74.02 % | 0.8947 | −4.30 pp |

On validation, accuracy **fell monotonically as T increased** at both values of α, and **rose with α** at T = 3. Only the two T = 1 configurations beat the scratch student. The selected configuration (`results/best_distillation_config.json`) is **T = 1, α = 0.3**.

![Temperature sensitivity](results/temperature_sensitivity.png)
![Hyperparameter heatmap](results/hyperparameter_heatmap.png)

## Final Test Results

Measured once on the 10,000 test images, after the selection was frozen (`results/test_classification_metrics.csv`):

| Model | Test accuracy | Macro F1 | Test cross-entropy |
|---|---|---|---|
| Teacher | **91.11 %** | 0.9113 | 0.2826 |
| Scratch student | 77.18 % | 0.7665 | 0.6328 |
| Original distilled student (T = 3, α = 0.3) | 75.04 % | 0.7457 | 0.8309 |
| Best distilled student (T = 1, α = 0.3) | 77.60 % | 0.7706 | 0.6111 |

- **Best distilled vs scratch student:** **+0.42 pp** (relative error reduction 1.84 %, 3.02 % of the teacher–student gap recovered, 85.17 % of the teacher's accuracy retained).
- **Original distilled vs scratch student:** **−2.14 pp**. The negative Phase 3 result also holds on the test set.
- **Best vs original distilled student:** **+2.56 pp**.
- **Paired bootstrap 95 % CI** for the best-distilled minus scratch accuracy (2,000 resamples, seed 42): **[−0.08, +0.90] pp**. The interval includes zero, so the improvement is **not statistically significant at the 95 % level**. This does not show that the two models are equivalent. The interval reflects only which test images were sampled, not variation across training seeds.

## Model Compression and Efficiency

All three students share one architecture. The parameter, storage and speed savings therefore come from the **small architecture, not from distillation**; the scratch student has them too. Benchmarks ran on an Apple M3 CPU with TensorFlow 2.19.1, using a `tf.function` inference path and 3 rounds per model (`results/benchmark_environment.json`).

| Metric | Teacher | Each student |
|---|---|---|
| Parameters | 897,802 | 6,186 (**145.1×** fewer, −99.31 %) |
| Weight memory (array bytes) | 3,591,208 B | 24,744 B (145.1×) |
| Inference-only `.keras` file | 3,561 KiB | 52.5 KiB (**67.8×** smaller, −98.52 %) |
| Single-image latency, p50 / p95 / p99 | 0.334 / 0.419 / 0.551 ms | 0.157 / 0.226–0.229 / 0.242–0.250 ms |
| p50 / p95 speedup | — | **≈ 2.1×** / ≈ 1.8× |

| Throughput (images/s) | Batch 1 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| Teacher | 2,590 | 9,882 | 12,675 | 14,487 | 15,789 |
| Students (range across the three) | 5,430–5,579 | 23,302–31,371 | 42,479–44,563 | 51,631–53,721 | 61,816–63,728 |

- **Throughput gain grows with batch size**, from about 2.1× at batch 1 to **about 4×** at batch 128.
- **Storage shrinks less than parameters** (67.8× vs 145×) because every serialized file carries a fixed amount of configuration data.
- **Differences among the three students** come from measurement noise, since they are the same model architecture.
- **A 145× parameter cut does not mean 145× faster.** At batch size 1, fixed per-call overhead dominates.

![Final model dashboard](results/final_model_dashboard.png)
![Accuracy-efficiency trade-off](results/accuracy_efficiency_tradeoff.png)

## Error Analysis

- **Easiest and hardest classes.** The easiest are Trouser, Bag and Sandal. The hardest are Shirt, Pullover and Coat: even the teacher reaches only 0.76 F1 on Shirt, and the students about 0.33.
- **Common confusions.** For the students, Shirt is confused with Coat, T-shirt/top and Pullover, and Pullover with Coat. For the teacher, T-shirt/top is mistaken for Shirt (123 images) and Pullover for Coat (115).
- **Paired outcomes, scratch vs best distilled.** Both correct on 7,418 images, both wrong on 1,940, scratch-only correct on 300 and distilled-only correct on 342.
- **Per class, best distilled vs scratch student.** F1 improved on Coat (+0.043), T-shirt/top (+0.019) and Sneaker (+0.017), and fell on Shirt (−0.021) and Pullover (−0.018). The original distilled student had a lower F1 than the scratch student on all 10 classes.

![Row-normalised confusion matrices](results/normalized_confusion_matrices.png)

## Key Findings

1. **The original distillation configuration (T = 3, α = 0.3) underperformed the scratch student**, by −2.10 pp on validation and −2.14 pp on test.
2. **Tuning improved distillation.** Lower temperatures and higher α helped, and T = 1, α = 0.3 was +2.56 pp above the original on test.
3. **The best distilled student was +0.42 pp above the scratch student on test, but the statistical evidence is inconclusive** (95 % CI [−0.08, +0.90] pp).
4. **The lightweight student architecture delivers the efficiency:** 145× fewer parameters, 68× smaller files, about 2× lower latency and about 4× higher throughput at batch size 128.
5. **The scratch student remains a practical choice.** It has the same efficiency, and its training is simpler and about half as expensive, because distillation also runs the teacher on every batch and needed a ten-run search.

*Hypotheses, not tested:* a larger student or a longer training budget might benefit from higher temperatures, and the small T = 1 gain may act more like label smoothing than a transfer of "dark knowledge".

## Limitations

- One random seed, with no multi-seed robustness analysis; one dataset; one teacher and one student architecture; a fixed 10-epoch budget.
- A limited search: 10 of 16 (T, α) combinations.
- Validation scores of the selected configuration are optimistic because of the selection step. The test set was used once.
- **CPU-only benchmarks on one Apple M3 machine.** Thermal state and system load affect them: a repeat run measured a p95 speedup of about 2.4× instead of about 1.8×.
- **Training times are wall-clock values that varied between runs.** For example, the scratch student took 39–56 s in different runs.
- No measurement of peak runtime memory, no GPU or production API latency benchmark, and no quantisation.

## Repository Structure

```
knowledge_distillation_Lab5/
├── Knowledge_Distillation.ipynb   # complete implementation, executed with outputs (Sections 1–40)
├── README.md
├── requirements.txt
├── .gitignore                     # excludes .venv/, models/, data/, checkpoints
├── results/                       # measured metrics (CSV/JSON) and figures (PNG)
│   ├── experiments/               # per-configuration training histories (9 CSVs)
│   ├── *_history.csv              # teacher, scratch student and distilled student histories
│   ├── hyperparameter_experiments.csv, best_distillation_config.json
│   ├── test_classification_metrics.csv, per_class_metrics.csv, paired_prediction_outcomes.csv
│   ├── model_compression_benchmark.csv, inference_latency_*.csv, inference_throughput_*.csv
│   ├── distillation_effectiveness.csv, final_model_comparison.csv, benchmark_environment.json
│   └── *.png                      # 20 figures produced by the notebook
└── models/                        # generated locally, ignored by Git
```

Trained checkpoints (`models/`), the virtual environment (`.venv/`) and downloaded data are **not** in the repository.

## Reproduction

**Tested environment:** macOS on Apple Silicon (M3, CPU only), Python 3.12.2, TensorFlow 2.19.1, Keras 3.15.1, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.9.1, Matplotlib 3.11.2, seaborn 0.13.2. Other platforms within the ranges in `requirements.txt` should work, but were not tested. Results may differ slightly on other hardware.

```bash
git clone https://github.com/nishanth3112/MLOPS_labs.git
cd MLOPS_labs/knowledge_distillation_Lab5
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name mlops-lab5 --display-name "Python (MLOps Lab 5)"
jupyter notebook Knowledge_Distillation.ipynb
```

In Jupyter, select the **Python (MLOps Lab 5)** kernel, then **Kernel → Restart & Run All**. The notebook must be started from `knowledge_distillation_Lab5/` so its relative paths resolve.

- **Full reproduction** trains the teacher, the scratch student and all ten distilled students, then evaluates and benchmarks them. It took about 20 minutes on an Apple M3 CPU. Fashion-MNIST is downloaded automatically on the first run.
- **Re-running evaluation only.** The trained models are not included in this repository, so a fresh clone must run the full notebook once to create them. After that, the evaluation and benchmarks can be repeated without retraining: run Sections 1–7 (setup, data and model builders, no training), then Sections 28–40, which load the models from `models/`. There is no separate evaluation-only switch.

## References

- R. Mohammadi, *MLOps — Knowledge Distillation lab*: <https://github.com/raminmohammadi/MLOps/tree/main/Labs/Model_Development/Knowledge_Distiltion>
- H. Xiao, K. Rasul and R. Vollgraf, *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, arXiv:1708.07747, 2017: <https://github.com/zalandoresearch/fashion-mnist>
- G. Hinton, O. Vinyals and J. Dean, *Distilling the Knowledge in a Neural Network*, arXiv:1503.02531, 2015: <https://arxiv.org/abs/1503.02531>
- Keras, *Knowledge Distillation* example: <https://keras.io/examples/vision/knowledge_distillation/>
- TensorFlow / Keras documentation: <https://www.tensorflow.org/api_docs> and <https://keras.io/api/>
