---
title: Baikal Wildlife Classification
---

# Baikal Wildlife Classification

Web inferensi untuk klasifikasi sekuens kamera jebak 8 kelas satwa pada subset Baikal PACTraD menggunakan ensemble dual-path (`ConvNeXt-V2-Tiny`, `DINOv2-Base`, `XGBoost`) dan agregasi reliabilitas `TSK–AdaBoost.R2`.

Deployment menggunakan Dockerfile CPU-only, dengan FastAPI/Uvicorn membaca port dari environment `PORT` (default 7860). Device inferensi dipaksa ke CPU melalui `BAIKAL_DEVICE=cpu`; ensemble tetap menjadi model default dan routing Otomatis menjalankan MegaDetector sebelum klasifikasi. Endpoint menyediakan prediksi biasa dan streaming progres; `/health` menampilkan device model yang aktif.
repository modelling : https://github.com/Fahmialfayadh/baikal-wildlife-recognition
