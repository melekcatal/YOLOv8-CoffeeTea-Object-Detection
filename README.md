# ☕🍵 YOLOv8 Coffee & Tea Object Detection

Bu proje, **YOLOv8 nesne tespit modeli** kullanılarak **kahve fincanı** ve **çay bardağı** nesnelerinin otomatik olarak tespit edilmesini amaçlamaktadır.

BU çalışma, **Makine Öğrenmesi** dersi kapsamında, derste işlenen YOLOv8 uygulaması temel alınarak geliştirilmiştir.  
Proje boyunca özel olarak oluşturulan ve etiketlenen bir veri seti kullanılmıştır.

---

## 👩‍🎓 Geliştirici Bilgileri

- **Ad:** Melek  
- **Soyad:** ÇATAL  
- **Okul Numarası:** 2212721039  
- **GitHub Repo:**  
  https://github.com/melekcatal/YOLOv8-CoffeeTea-Object-Detection

---

## 📑 İçindekiler

- Proje Açıklaması  
- Kullanılan Teknolojiler  
- Kurulum  
- Kullanım  
- Dosya Yapısı  
- Model Eğitimi  
- Proje Detayları  
- GUI Tasarımı  

---

## 📌 Proje Açıklaması

Bu projede, görsel olarak birbirine benzeyen iki nesne olan  
**kahve fincanı** ve **çay bardağı** için bir **nesne tespit (object detection)** uygulaması geliştirilmiştir.

Veri seti tamamen özel olarak oluşturulmuş, görüntüler manuel olarak etiketlenmiş ve YOLO formatına uygun hale getirilmiştir.  
Eğitim sonrası elde edilen model, grafik arayüz (GUI) üzerinden test edilebilmektedir.

---

## 🛠️ Kullanılan Teknolojiler

- 🐍 Python 3  
- 🧠 YOLOv8 (Ultralytics)  
- 📷 OpenCV  
- 🖥️ PyQt5  
- 🏷️ LabelImg  
- ☁️ Google Colab  

---

## ⚙️ Kurulum

Gerekli Python kütüphanelerini yüklemek için aşağıdaki komut çalıştırılır:

```bash
pip install ultralytics opencv-python pyqt5
```

---

## ▶️ Kullanım

Eğitilmiş model, PyQt5 ile geliştirilen bir grafik arayüz (GUI) üzerinden kullanılmaktadır.

GUI uygulamasını çalıştırmak için:
```bash
cd gui
python gui_app.py
```
GUI üzerinden şu işlemler gerçekleştirilebilir:

📂 Görsel seçme

🔍 Nesne tespiti çalıştırma

📊 Tespit edilen nesnelerin sınıf ve adet bilgisini görüntüleme

💾 Sonuç görselini kaydetme

---

📁 Dosya Yapısı

```bash
YOLOv8-CoffeeTea-Object-Detection
│
├── gui/
│   ├── gui_app.py
│   ├── best.pt
│   ├── result.jpg
│   ├── result1.jpg
│   └── result3.jpg
│
├── dataset/
│   ├── data.yaml
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
│
├── results/
│   ├── confusion_matrix.png
│   ├── BoxPR_curve.png
│   ├── BoxP_curve.png
│   ├── BoxR_curve.png
│   ├── BoxF1_curve.png
│   └── results.png
│
└── notebooks/
    └── yolov8_training.ipynb
```

---
## 🧠 Model Eğitimi

Model, YOLOv8n (nano) mimarisi kullanılarak
transfer öğrenme (transfer learning) yaklaşımıyla eğitilmiştir.

📌 Sınıf sayısı: 2

🖼️ Görüntü boyutu: 640×640

🔁 Epoch: 50

📊 Elde Edilen Performans Sonuçları

mAP@0.5: ≈ 0.99

Precision: ≈ 1.00

Recall: ≈ 1.00

F1-score: ≈ 1.00

Confusion matrix ve Precision–Recall (PR) eğrileri,
iki sınıf arasında herhangi bir karışma olmadığını göstermektedir.

---
## 🔍 Proje Detayları

Bu çalışma, YOLOv8 modelinin küçük ve özel veri setleri üzerinde
yüksek doğrulukla çalışabildiğini göstermektedir.

Veri setinin sınırlı boyutta olması nedeniyle,
gelecekte daha büyük ve çeşitli veri setleriyle
modelin genellenebilirliğinin artırılması hedeflenmektedir.

Proje; veri hazırlama, etiketleme, model eğitimi,
performans değerlendirme ve uygulama geliştirme aşamalarını
uçtan uca kapsamaktadır. ✅

---

## 🖥️ GUI Tasarımı

Aşağıda, PyQt5 kullanılarak geliştirilen grafik arayüz uygulamasına ait
örnek ekran görüntüleri yer almaktadır.


<img width="1247" height="738" alt="image" src="https://github.com/user-attachments/assets/868aa2b3-4edf-488c-a4c5-b8e1708ebcdb" />


<img width="1248" height="731" alt="image" src="https://github.com/user-attachments/assets/33d91d93-398e-4959-a086-19db4519913e" />


<img width="1245" height="732" alt="image" src="https://github.com/user-attachments/assets/26ebfc6b-0162-4eb9-8db6-1684d2424c51" />





