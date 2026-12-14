# Intel Image Classification - Sıfırdan CNN

PyTorch ile sıfırdan kurulmuş CNN, 6 sınıf: bina, orman, buzul, dağ, deniz, sokak.
Hazır model veya önceden eğitilmiş ağırlık kullanılmadı.

## Veri seti

[Intel Image Classification (Kaggle)](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)

Veri setini indirip `seg_train` ve `seg_test` klasörlerini `train.py` ile aynı yere koy.

## Kurulum ve çalıştırma

pip install torch torchvision gradio pillow scikit-learn matplotlib

python train.py    = eğitim, model.pth üretir

python app.py      = canlı tahmin arayüzü

## Sonuçlar

Test doğruluğu %88,6, macro F1 0,887, MCC 0,863.
