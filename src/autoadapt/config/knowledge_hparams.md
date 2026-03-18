## General Training Hyperparameters for Supervised Finetuning (SFT) and Direct Preference Optimization (DPO)

### per_device_train_batch_size

* Description: Number of training samples processed per device (e.g., GPU) in one forward/backward pass.
* Impact: Affects memory usage and training speed. Larger batch sizes improve stability but require more memory.
* Best Practices:
    * Use the largest batch size your hardware can support.
    * Combine with gradient accumulation if memory is limited.
    * Typical range: 4–64.

### gradient_accumulation_steps

* Description: Number of steps to accumulate gradients before performing an optimizer update.
* Impact: Simulates larger batch sizes without increasing memory usage.
* Best Practices:
    * Use when per_device_train_batch_size is small.
    * Effective batch size = batch_size × gradient_accumulation_steps.
    * Typical range: 1–16.

### learning_rate

Description: Controls the magnitude of weight updates during training.
Impact: Affects convergence speed and stability.
Best Practices:Use lower rates for full fine-tuning (e.g., 1e-5 to 5e-5).
Use higher rates for LoRA (e.g., 1e-4 to 5e-4).
Employ learning rate schedulers (e.g., cosine decay, linear warmup).
num_train_epochs

Description: Number of times the entire training dataset is passed through the model.
Impact: More epochs can improve performance but risk overfitting.
Best Practices:Monitor validation metrics to avoid overfitting.
LoRA often requires fewer epochs due to faster convergence.
Typical range: 3–10.


## LoRA-Specific Hyperparameters

### lora_r

* Description: Rank of the low-rank matrices used in LoRA.
* Impact: Determines the capacity of the adaptation. Higher values increase expressiveness and memory usage.
* Best Practices:
    * Start with r=8 for balance.
    * Typical range: 4–16, but could be higher depending on the task and data available.

### lora_alpha

* Description: Scaling factor applied to the LoRA updates.
* Impact: Controls the magnitude of the LoRA updates.
* Best Practices:
    * Often set to lora_alpha = lora_r × 2 or lora_r × 4. For example if lora_r is 16, then 32 or 64 should be a good value for lora_alpha.
    * Typical range: 16–64, but check lora_r before setting.

### lora_dropout

* Description: Dropout rate applied to LoRA layers during training.
* Impact: Helps prevent overfitting, especially on small datasets.
* Best Practices:
    * Use 0.05 or 0.1 for regularization.
    * Set to 0.0 if overfitting is not a concern.

### lora.quantization

* Description: Specifies whether and how LoRA layers are quantized (e.g., int8, nf4, fp4).
* Impact: Reduces memory usage and speeds up training/inference. May slightly affect accuracy.
* Best Practices:
    * Use quantization for efficiency.
    * Ensure compatibility with your framework and hardware.
    * Common options: None, int8, nf4, fp4.

## DPO-Specific Hyperparameter

### DPO Beta (dpo_train.beta)

* Description: Scaling factor that controls the strength of preference optimization in Direct Preference Optimization (DPO). It balances how strongly the model is pushed to prefer “chosen” responses over “rejected” ones relative to the reference model.

* Impact: Acts like a temperature / weighting on the preference loss.
Lower beta → softer preference updates, model stays closer to the reference model.
Higher beta → stronger preference pressure, model more aggressively fits the preference data.
Directly affects training stability, overfitting risk, and how much the model deviates from its original behavior.

* Best Practices:
    * Start with beta = 0.1, which is a widely used and stable default.
    * Increase beta if:
        * Preference data is high-quality, consistent, and low-noise.
        * You want stronger alignment with human or task-specific preferences.

    * Decrease beta if:
        * Preference data is noisy, sparse, or partially inconsistent.
        * You observe training instability or degraded generalization.

    * Tune beta jointly with:
        * learning_rate (higher beta often benefits from slightly lower LR).
        * LoRA capacity (lora_r, lora_alpha), since higher-capacity adapters can absorb stronger preference signals.

    * Typical range: 0.1 – 1.0
        * 0.1–0.3: conservative, stable alignment
        * 0.3–0.7: moderate preference shaping
        * 0.7–1.0: aggressive preference enforcement (use with caution)