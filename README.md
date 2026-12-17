---
title: Baikal Wildlife Classification
sdk: gradio
python_version: 3.12
app_file: app.py
app_port: 7860
hf_oauth: true
---

# Baikal Wildlife Classification

Web inferensi untuk klasifikasi sekuens kamera jebak 8 kelas satwa pada subset Baikal PACTraD menggunakan ensemble dual-path (`ConvNeXt-V2-Tiny`, `DINOv2-Base`, `XGBoost`) dan agregasi reliabilitas `TSK–AdaBoost.R2`.

Pada Hugging Face ZeroGPU, prediksi dijalankan melalui fungsi `run_gpu_prediction` yang terdaftar sebagai callback Gradio. Endpoint FastAPI `/api/predict` meneruskan payload ke fungsi yang sama; `/health` menampilkan device model yang aktif. Paket `spaces` disediakan oleh runtime HF dan tidak dicantumkan di `requirements.txt`.

UI meminta pengguna masuk dengan akun Hugging Face agar permintaan inferensi memakai kuota ZeroGPU akun, bukan kuota anonim berbasis IP.
repository modelling : https://github.com/Fahmialfayadh/baikal-wildlife-recognition
