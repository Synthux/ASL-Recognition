# American Sign Language (ASL) Recognition with Deep Learning

## Short Description

This project implements a high-capacity, GPU-optimized Convolutional Neural Network (CNN) engineered for the real-time classification of static American Sign Language (ASL) gestures. Operating on a comprehensive dataset of 86,999 images mapped across 29 distinct classes, the system establishes a robust disk-to-GPU data streaming pipeline that minimizes CPU overhead. The trained network achieves a stellar **98.79% validation accuracy**, providing reliable, standalone inference for 26 alphabetical tokens and 3 special control tokens (`space`, `del`, `nothing`).

---

## Key Features

- **High-Throughput Streaming Data Pipeline:** Bypasses CPU RAM bottlenecks using dynamic scaling, spatial caching, and asynchronous `.prefetch(tf.data.AUTOTUNE)` mechanisms to feed tensors directly from disk into GPU VRAM without memory bloat.
- **On-the-Fly GPU Augmentation:** Offloads the host CPU entirely by handling data augmentations (e.g., random horizontal flips) natively within Keras layers directly inside the GPU.
- **Tactical Regularization:** Mitigates overfitting and penalizes parameter co-adaptation by implementing strategically placed dropout layers (`Dropout(0.3)`) combined with pixel normalization.
- **Automated Weight Serialization:** Integrated with an automated `ModelCheckpoint` callback tracking validation metrics to cleanly serialize and freeze the highest-performing parameters into a standalone deployment container (`hand_gesture_model_BEST.keras`).
- **Granular Evaluation Metrics:** Out-of-the-box evaluation producing an overall 98.79% accuracy score with isolated per-class precision, recall, and F1-scores tracking stable convergence across all individual sign variations.

---

## Network Architecture

The deep architecture is intentionally customized to handle the complex boundaries of hand gestures while maintaining a low parameter blueprint compared to standard multi-layer perceptrons:

1. **Input Layer:** Accepts image tensors with a uniform resolution of $128 \times 128 \times 3$ (RGB channels).
2. **Pixel Normalization Block:** Applies a native `Rescaling(1.0 / 255)` layer to transition pixel intensities from $[0, 255]$ into a bounded $[0.0, 1.0]$ range, stabilizing gradient scales.
3. **In-VRAM Augmentation Block:** Integrates a sequential `RandomFlip("horizontal")` structure inside the GPU workspace.
4. **Feature Extraction Blocks:** Utilizes three progressive sequential convolutional layers (`Conv2D`) utilizing Rectified Linear Units (`ReLU`) as the activation function:
   - **Convolutional Block 1:** 32 filters, $3 \times 3$ kernel size, same padding + `MaxPooling2D` ($2 \times 2$ pool size).
   - **Convolutional Block 2:** 64 filters, $3 \times 3$ kernel size, same padding + `MaxPooling2D` ($2 \times 2$ pool size).
   - **Convolutional Block 3:** 128 filters, $3 \times 3$ kernel size, same padding + `MaxPooling2D` ($2 \times 2$ pool size).
5. **Dimensionality Reduction:** A terminal `Flatten` layer collapses multi-dimensional spatial matrices into a tight 1D feature mapping array.
6. **Fully Connected Classifier Block:** A dense layer with 128 hidden neurons (`Dense(128, activation="relu")`) followed by a strict regularization layer (`Dropout(0.3)`).
7. **Categorical Output Layer:** A 29-node projection layer (`Dense(29)`) wrapped in a `Softmax` activation function to distribute clear, strict probability metrics over all 29 gesture variations.

```mermaid
graph TD
    A[Input Image Tensor <br> 128x128x3] --> B[Rescaling Layer <br> 1.0 / 255]
    B --> C[GPU Augmentation <br> RandomFlip: horizontal]

    subgraph Convolutional Block 1
        C --> D[Conv2D <br> 32 filters, 3x3, ReLU]
        D --> E[MaxPooling2D <br> pool 2x2]
    end

    subgraph Convolutional Block 2
        E --> F[Conv2D <br> 64 filters, 3x3, ReLU]
        F --> G[MaxPooling2D <br> pool 2x2]
    end

    subgraph Convolutional Block 3
        G --> H[Conv2D <br> 128 filters, 3x3, ReLU]
        H --> I[MaxPooling2D <br> pool 2x2]
    end

    subgraph Fully Connected Classifier
        I --> J[Flatten Layer]
        J --> K[Dense Layer <br> 128 units, ReLU]
        K --> L[Dropout Layer <br> rate: 0.3]
    end

    L --> M[Output Dense Layer <br> 29 units, Softmax]
    M --> N([29 Categorical Probabilities])

    style A fill:#f9f,stroke:#333,stroke-width:2px
    style M fill:#bbf,stroke:#333,stroke-width:2px
    style N fill:#bfb,stroke:#333,stroke-width:2px
```

---

## Training Methodology & Hyperparameters

- **Dataset Scale:** 86,999 raw images (split dynamically into 69,600 training files and 17,399 validation elements using an $80/20$ division ratio).
- **Optimizer:** Adam Optimizer initialized with a stable base learning rate locked at `0.001`.
- **Mini-Batch Size:** Formally optimized and locked at `128` to satisfy maximum GPU VRAM throughput and smooth out the gradient descent trajectory.
- **Loss Function:** `sparse_categorical_crossentropy`.
- **Convergence Duration:** 12 structured training epochs yielding a definitive accuracy peak of **98.79%**.

---

## Repository Structure

```text
├── hand_gesture_model.ipynb       # Jupyter Notebook containing stream pipelines and training steps
├── hand_gesture_model_BEST.keras  # Ready-to-use serialized model/deployment container
├── asl_alphabet_test.zip          # American Sign Language (ASL) gestures dataset
└── README.md                      # Project overview and architectural blueprint
```
