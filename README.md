# Paralel Regresyon Analizi

Bu proje, Lineer Regresyon modelinin tahmin (inference) aşamasını Python `multiprocessing` kütüphanesi kullanarak paralelleştirir ve performans analizi (Hızlanma & Verimlilik) yapar.

## Özellikler
- **Data Parallelism:** Veri işlemci sayısına göre parçalanır.
- **Yük Simülasyonu:** İşlemci darboğazını ölçmek için yapay hesaplama yükü eklenmiştir.
- **Analiz:** 1, 4, 8 ve 16 çekirdek ile testler yapılıp grafik çizer.

## Gereksinimler
- Python 3.x
- `numpy`, `pandas`, `matplotlib`
- `housing.csv` dosyası

## Kurulum
```bash
pip install numpy pandas matplotlib
```

## Çalıştırma
```bash
python main.py
```
Program çalıştıktan sonra sonuçları konsola yazar ve `performans_grafikleri.png` dosyasını oluşturur.
