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

Pada Hugging Face ZeroGPU, prediksi dijalankan melalui fungsi `run_gpu_prediction` yang terdaftar sebagai callback Gradio. Ensemble tetap menjadi model default; Full frame menjadi routing default seperti aplikasi Streamlit sebelumnya, sementara Otomatis menjalankan MegaDetector sebelum klasifikasi. Endpoint FastAPI `/api/predict` meneruskan payload ke fungsi yang sama; `/health` menampilkan device model yang aktif. Paket `spaces` disediakan oleh runtime HF dan tidak dicantumkan di `requirements.txt`.

Prediksi anonim tetap tersedia. Jika kuota anonim ZeroGPU habis, UI menawarkan HF OAuth opsional agar permintaan berikutnya memakai kuota akun pengguna; login tidak melewati kuota akun yang sudah habis.
repository modelling : https://github.com/Fahmialfayadh/baikal-wildlife-recognition
