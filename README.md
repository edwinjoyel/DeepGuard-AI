# DeepGuard AI: Locally Deployed Deepfake Detection Pipeline

The rapid spread of highly realistic manipulated media poses a severe threat to digital authenticity and personal privacy. **DeepGuard AI** is a locally deployed deepfake detection pipeline designed to bridge the gap between advanced anomaly detection and everyday practical usability. 

Serving as a reliable diagnostic tool, this offline application provides a secure, privacy-first environment for analyzing suspect video footage. It utilizes a Cross-Efficient Vision Transformer architecture—combining MTCNN for precise facial extraction, EfficientNet-B0 for pixel-level artifact analysis, and a Vision Transformer (ViT) for global spatial evaluation. Crucially, the system provides Explainable AI (XAI) visual feedback, ensuring transparency in its decision-making process.

## System Architecture & Stack

The application decouples heavy tensor computation from the presentation layer, building a completely self-contained local environment:

*   **Presentation Layer:** Streamlit-driven reactive web dashboard for streamlined media ingestion.
*   **Preprocessing Pipeline:** OpenCV for fast multi-threaded frame parsing coupled with Multi-Task Cascaded Convolutional Networks (MTCNN) for structural facial extraction.
*   **Deep Learning Backend:** Hybrid Cross-Efficient Vision Transformer architecture combining spatial feature map tracking (EfficientNet-B0) with global attention mechanisms (ViT) implemented in PyTorch.
*   **Hardware Compute:** Native execution via CUDA cores on local NVIDIA GPUs to achieve low-latency inference.

## Operational Lifecycle

1.  **Media Ingestion:** Ingests uncompressed `.mp4` video objects securely through a drag-and-drop boundary interface.
2.  **Deterministic Downsampling:** Queries file metadata dynamically to extract mathematically equidistant frames (1 FPS baseline), neutralizing temporal redundancy and mitigating out-of-memory overhead.
3.  **Facial Segmentation:** The MTCNN module runs mathematical bounding box calculations over localized pixel regions to isolate and crop facial landmarks.
4.  **Ensemble Inference:** Tensors are routed through the pre-trained attention layers to cross-examine micro-blending artifacts against structural inconsistencies.
5.  **Explainable AI (XAI) Output:** Bypasses black-box obscurity by rendering the exact analyzed frame segments alongside a continuous decimal confidence map.
6.  **Volatile File Purging:** Triggers aggressive cleanup sequences upon execution to completely erase transient video blocks and image files, ensuring total biometric data isolation.

---
**Lead Engineer:** Edwin Joyel J S