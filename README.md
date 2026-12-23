# Image Classifier API

ResNet50 modeli ile `Faces`, `Motorbikes`, `airplanes` sınıflandırması.

## Çalıştırma
```bash
docker-compose up
```

## Kullanım
Tarayıcı: http://localhost:7001/docs

```bash
curl -F "file=@ornek.jpg" http://localhost:7001/predict
```
