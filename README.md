# Vexion-Image

**Autoregressive Text-to-Image & Image-to-Image Generation on a Single Consumer GPU (16 GB VRAM)**

![Status](https://img.shields.io/badge/Status-Active_Research-blue)
![Hardware](https://img.shields.io/badge/Hardware-RTX_4060_Ti_16GB-green)
![Architecture](https://img.shields.io/badge/Architecture-AR_%2B_DC--AE_%2B_FlowHead-orange)

**Vexion-Image** is a custom GPT-style autoregressive image generation model designed from scratch to train and run locally on a single consumer GPU with **16 GB VRAM**, while scaling cleanly toward larger configurations (`Vexion-Image-XL`).

> **Note:** Training code and public checkpoints will be uploaded to this repository and Hugging Face once the first full-scale training run (`1,000+` images) is validated.

---

## 1. Key Goals

* **100% Local Execution:** Full pipeline—from latent caching to inference—runs offline on consumer hardware with zero cloud dependencies.
* **Unified T2I & I2I Architecture:** Designed to support both Text-to-Image generation and Image-to-Image editing within a single model file and unified context format.
* **Full HD (`1080p`) Efficiency:** Uses high-compression continuous latents instead of discrete VQGAN tokens to keep sequence lengths short and VRAM usage under 16 GB.

---

## 2. Architecture Overview

To handle `1080p` images without running out of memory, **Vexion-Image** combines four core components:

* **DC-AE (Deep Compression Autoencoder):** Compresses images spatially by **32×** into continuous latent representations. A `1920×1088` frame becomes just **2,040 latent vectors** (~2,050–2,090 total tokens including text prompts).
* **Autoregressive Transformer + 2D-RoPE:** A causal decoder-only transformer with KV-cache support. **2D Rotary Position Embeddings (2D-RoPE)** encode explicit `(X, Y)` spatial coordinates for every latent patch.
* **FlowHead (Flow Matching):** Instead of a discrete vocabulary softmax layer, a lightweight **4-layer FlowHead** predicts continuous latent vectors directly, eliminating quantization artifacts.
* **VRAM Optimizations:** Pre-cached DC-AE latents (encoder is unloaded during training) combined with `gradient checkpointing`.

---

## 3. Dataset & Prompt Strategy

* **Resolution:** Standardized around `1080p` (`~2,050–2,090` tokens per sample).
* **Paired `.txt` Captions:** Every image is paired with a natural-language description.
* **Anti-Template Prompting:** Training exclusively on rigid, hyper-structured synthetic captions causes models to fail on casual human prompts. Captions are intentionally mixed—combining manual human descriptions for simpler scenes with natural, conversational AI-assisted descriptions for complex frames.

---

## 4. Capacity Scaling Benchmark (`hidden_size` 512 vs. 1024)

To isolate how model width affects visual fidelity before scaling the dataset, two configurations were trained on the exact same **26-image test set** for **10,000 steps** (`3,000` initial steps + `7,000` continued steps) on a single **RTX 4060 Ti 16GB**:

| Model Variant | `hidden_size` | Layers / Heads | Approx. Params | Training Time (10k steps) |
| :--- | :---: | :---: | :---: | :---: |
| **Vexion-Image-Tiny** | `512` | `8` / `8` | ~55M | < 1.0 hour |
| **Vexion-Image-Medium** | `1024` | 20 | 16 | ~1.3 hours |

### Model Configs (`config.json`)

**`hidden_size = 512` (~55M):**

```json
{
  "note": 
  "architectures": ["VexionImageModel"],
  "model_type": "vexion_image",
  "vocab_size": 32000,
  "hidden_size": 512,
  "num_hidden_layers": 8,
  "num_attention_heads": 8,
  "intermediate_size": 2048,
  "hidden_act": "gelu",
  "max_position_embeddings": 4096,
  "initializer_range": 0.02,
  "layer_norm_eps": 1e-05,
  "dropout": 0.0,
  "ckpt_step": 1,
  "latent_dim": 32,
  "input_noise_std": 0.15,
  "flow_mlp_dim": 1024,
  "flow_depth": 4,
  "dcae_model_id": "mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers",
  "dcae_scaling_factor": 0.41407,
  "pad_token_id": 0,
  "bos_token_id": 8,
  "eos_token_id": 8
}
```

**`hidden_size = 1024`:**

```json
{
  "note": 
  "architectures": ["VexionImageModel"],
  "model_type": "vexion_image",
  "vocab_size": 32000,
  "hidden_size": 1024,
  "num_hidden_layers": 20,
  "num_attention_heads": 16,
  "intermediate_size": 4096,
  "hidden_act": "gelu",
  "max_position_embeddings": 4096,
  "initializer_range": 0.02,
  "layer_norm_eps": 1e-05,
  "dropout": 0.0,
  "ckpt_step": 1,
  "latent_dim": 32,
  "input_noise_std": 0.15,
  "flow_mlp_dim": 1024,
  "flow_depth": 4,
  "dcae_model_id": "mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers",
  "dcae_scaling_factor": 0.41407,
  "pad_token_id": 0,
  "bos_token_id": 8,
  "eos_token_id": 8
}
```

---

### Case 1: Close-Up Object & Fine Details (GoPro)

> **Prompt:** *`A photo of the GoPro Hero 5 Black action camera, which is being held by a person’s hand, but it’s actually being held by two fingers: the index finger and the thumb. The background is a home floor, but it’s blurred.`*

**Ground Truth:**

![Original](https://github.com/user-attachments/assets/abacf20b-3162-45f0-831b-56b5866f0530)

**`hidden_size = 512` @ 10k steps:**

![512_10k](https://github.com/user-attachments/assets/781b3898-efde-4572-a01e-4e09cad6e794)

**`hidden_size = 1024` @ 10k steps:**

![1024_10k](https://github.com/user-attachments/assets/5947c52a-6f73-4c49-a95d-0f5b1ad35136)

**Observations:**
* Scaling `hidden_size` from `512` to `1024` produces a massive jump in texture fidelity: skin pores, fine hair on fingers, lens reflections, matte plastic grain, and the `GoPro` logo are accurately reconstructed.
* **Proof of genuine latent synthesis (not file copying):** On the monochrome LCD screen, the original `05` shifts to `06`, the top text line (`1080 60 W`) shows typical neural character warping, and a faint latent grid seam is visible along the far right border.

---

### Case 2: Complex Scene, Gear & Environment

To verify that the model is not merely memorizing a single object angle, the exact same checkpoints were evaluated on a complex outdoor scene featuring a character in tactical gear, foliage, and damaged buildings.

> **Prompt:** *"Let’s create a character from the Russian Armed Forces. Let’s give him military clothing; the background should be an abandoned, bombed‑out small village with modern two‑story houses; the photo should be photorealistic, with maximum realism, as if it were a real photo. Cover his face with a mask, so to speak — the kind that usually covers the mouth and nose; the view should be from the front; he should be holding an AK‑12 assault rifle in front of him; in the far, far background, you should barely be able to see the 5–9‑storey “panel” buildings. The lens is slightly blurred, just a tiny bit, as if the phone had been lying in the dirt somewhere and had just been wiped clean."*

**`hidden_size = 512` @ 3k steps:**

![512_3k](https://github.com/user-attachments/assets/9125ab0f-5273-44bb-af6c-3e130fbef7b6)

**`hidden_size = 512` @ 10k steps:**

![512_10k](https://github.com/user-attachments/assets/eba2f556-bad2-436a-8940-ac7ecd3396b7)

**`hidden_size = 1024` @ 3k steps:**

![1024_3k](https://github.com/user-attachments/assets/a20b1082-2ff7-4d35-8880-3cd4a57f0fab)

**`hidden_size = 1024` @ 10k steps:**

![1024_10k](https://github.com/user-attachments/assets/df7bc37d-2997-432d-97c3-4f3b2c9dfd16)

**Observations:**
* **`hidden_size = 512`:** Produces abstract vertical streaks at 3k steps and only captures rough silhouette placement and sky contrast by 10k steps.
* **`hidden_size = 1024`:** Still abstract at 3k steps, but resolves into a coherent scene at 10k steps—clearly rendering the helmet, balaclava, camouflage folds, armband, rifle, bare tree branches, and background structure, with light step-10k grain and a minor right-edge latent boundary artifact.

---

## 5. Key Takeaways & Roadmap

1. **Architecture Validated, Width Was the Bottleneck:** The `AR + DC-AE + 2D-RoPE + FlowHead` pipeline works reliably on 16 GB VRAM. However, `55M` parameters (`hidden_size = 512`) lack the representational capacity for photorealistic textures regardless of dataset size. Moving to `hidden_size = 1024` immediately unlocks high-frequency detail.
2. **10,000 Steps Is Just Warmup:** Even on 26 diverse samples, additional steps are required to clean up fine text and boundary seams.

### Next Steps
- [x] Validate `AR + DC-AE + 2D-RoPE + FlowHead` pipeline on 16 GB VRAM
- [x] Benchmark `hidden_size = 512` vs. `hidden_size = 1024` on identical data
- [ ] Building a personal dataset for fine‑tuning models in photorealism and object recognition, containing 1,000+ photos at 1080p resolution.
- [x] A general dataset for pre‑training models containing 20,000+ photos.
- [ ] Scale architecture to **`hidden_size = 2048–2560`** within 16 GB VRAM constraints
- [ ] Release training code and first public weights on Hugging Face

---

> **Disclaimer:** *This project is an independent, non-commercial research effort. All images used in training and testing were sourced from open web collections or generated by third-party models strictly for educational and research purposes. The author is not affiliated with Google, OpenAI, Microsoft, or any referenced entities.*
