import numpy as np
import pandas as pd
import time
import multiprocessing
from multiprocessing import Pool
import matplotlib.pyplot as plt

def predict_chunk(args):
    """
    Paralel işlem için yardımcı fonksiyon.
    args: (X_chunk, weights, bias)
    Döndürür: Parça için tahmin vektörü
    """
    X_chunk, w, b = args
    
    # Simülasyon: Karmaşık bir model veya özellik çıkarımı (Feature Engineering) işlemi.
    # İşlemciyi yormak için ağır matematiksel işlemler yapıyoruz.
    temp_chunk = X_chunk
    for _ in range(500):  
        temp_chunk = np.sin(temp_chunk) * np.cos(temp_chunk) + np.sqrt(np.abs(temp_chunk))
        
    # Matris çarpımı: X_chunk (N_chunk x 4) nokta çarpım w (4,) -> (N_chunk,)
    return np.dot(X_chunk, w) + b

class ParallelLinearRegression:
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.lr = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None
        
    def fit(self, X, y):
        # Katsayıları (ağırlıkları) almak için basit bir fit işlemi ile başlıyoruz
        # Bu proje için 'eğitim' aşamasının paralelleştirilmesi özellikle istenmemiştir,
        # odak noktası hesaplama yüküdür (Eğitim veya Tahmin),
        # ancak tahmin yapmak için ağırlıklara ihtiyacımız var.
        # Anında fit etmek için Normal Denklemi kullanacağız: w = (X^T X)^-1 X^T y
        X_b = np.c_[np.ones((len(X), 1)), X] # Bias terimi sütunu ekle
        theta = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)
        self.bias = theta[0]
        self.weights = theta[1:]
        print(f"Model Eğitildi. Ağırlıklar: {self.weights}, Bias: {self.bias:.2f}")

    def predict_serial(self, X):
        """
        Standart numpy nokta çarpımı (Kabaca CPU üzerinde seri çalışma,
        numpy BLAS kullansa ve iş parçacıklı olabilse de, bunu temel (baseline) kabul ediyoruz).
        Karşılaştırma için 'tamamen' seri Python yapmak adına döngüler yazabilirdik,
        ancak numpy nokta çarpımı standart temeldir.
        Ödevin 'paralel hızlanma'ya karşı 'seri'yi göstermesi adına,
        aynı ağır işlemi burada da seri olarak yapıyoruz.
        """
        # Aynı ağır işlemi seri modda yapalım
        temp_chunk = X
        for _ in range(500):
            temp_chunk = np.sin(temp_chunk) * np.cos(temp_chunk) + np.sqrt(np.abs(temp_chunk))
            
        return np.dot(X, self.weights) + self.bias

    def predict_parallel(self, X, num_processes):
        """
        Multiprocessing kullanarak paralel tahmin.
        X'i parçalara böler ve işçi (worker) Havuzu kullanır.
        """
        # Veriyi parçalara böl
        chunk_size = int(np.ceil(len(X) / num_processes))
        chunks = []
        for i in range(0, len(X), chunk_size):
            X_chunk = X[i:i + chunk_size]
            chunks.append((X_chunk, self.weights, self.bias))
        
        with Pool(processes=num_processes) as pool:
            results = pool.map(predict_chunk, chunks)
            
        return np.concatenate(results)

def run_benchmark():
    # 1. Veriyi Yükle
    try:
        df = pd.read_csv('housing.csv')
    except FileNotFoundError:
        print("Hata: housing.csv bulunamadı.")
        return

    # Ödev gereksinimlerine göre 4 özellik ve 1 hedef seçimi
    # Özellikler: Toplam Oda, Toplam Yatak Odası, Medyan Gelir, Ev Medyan Yaşı
    # Hedef: Medyan Ev Değeri
    
    # Eksik değerleri yönet (total_bedrooms sütununda genellikle NaN olur)
    df = df.dropna()
    
    feature_cols = ['total_rooms', 'total_bedrooms', 'median_income', 'housing_median_age']
    target_col = 'median_house_value'
    
    X = df[feature_cols].values
    y = df[target_col].values
    
    print(f"housing.csv yüklendi. Boyut: {X.shape}")
    
    # Daha iyi sayısal kararlılık için özellikleri normalize et
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0)
    X = (X - X_mean) / X_std

    # 2. Modeli Başlat
    model = ParallelLinearRegression()
    print("Model eğitiliyor...")
    model.fit(X, y)
    
    # 3. Kıyaslama (Benchmark)
    # Paralelleştirmeyi görünür kılmak için iş yükünü etkili bir şekilde artıracağız.
    # Multiprocessing maliyetini aşmak için önemli bir veri boyutuna ihtiyacımız var.
    # Kıyaslama için veri boyutunu ayarlıyoruz.
    # İşlem başına yükü artırdığımız için (döngü ile), 
    # ~1.000.000 satır civarı yeterli olacaktır.
    n_rows = X.shape[0]
    tile_count = 1000000 // n_rows
    if tile_count < 1: tile_count = 1
    
    X_bench = np.tile(X, (tile_count, 1)) 
    print(f"Benchmark Veri Seti Boyutu: {X_bench.shape}")

    processors = [1, 4, 8, 16]
    times = []
    
    print("\n--- Benchmark Başlıyor ---")
    for p in processors:
        start_time = time.time()
        if p == 1:
            # Seri metodu çalıştır
            _ = model.predict_serial(X_bench)
        else:
            # Paralel metodu çalıştır
            _ = model.predict_parallel(X_bench, p)
        
        end_time = time.time()
        elapsed = end_time - start_time
        times.append(elapsed)
        print(f"İşlemciler: {p:2d} | Süre: {elapsed:.4f} s")

    # 4. Sonuçları Analiz Et
    serial_time = times[0]
    speedups = [serial_time / t for t in times]
    efficiencies = [s / p for s, p in zip(speedups, processors)]
    
    print("\n--- Sonuçlar ---")
    print(f"{'Çekirdek':<10} {'Süre(s)':<10} {'Hızlanma':<10} {'Verimlilik':<10}")
    for i, p in enumerate(processors):
        print(f"{p:<10} {times[i]:<10.4f} {speedups[i]:<10.2f} {efficiencies[i]:<10.2f}")

    # 5. Grafik Çizimi
    plt.figure(figsize=(12, 5))
    
    # Hızlanma Grafiği
    plt.subplot(1, 2, 1)
    plt.plot(processors, speedups, 'o-', label='Gerçek Hızlanma')
    plt.plot(processors, processors, 'r--', label='İdeal Hızlanma')
    plt.xlabel('İşlemci Sayısı')
    plt.ylabel('Hızlanma (Speedup)')
    plt.title('Hızlanma vs İşlemci Sayısı')
    plt.legend()
    plt.grid(True)
    
    # Verimlilik Grafiği
    plt.subplot(1, 2, 2)
    plt.plot(processors, efficiencies, 'o-', color='green')
    plt.plot([1, 16], [1, 1], 'r--', label='İdeal Verimlilik')
    plt.xlabel('İşlemci Sayısı')
    plt.ylabel('Verimlilik (Efficiency)')
    plt.title('Verimlilik vs İşlemci Sayısı')
    plt.legend()
    plt.grid(True)
    
    plt.savefig('performans_grafikleri.png')
    print("\nGrafikler performans_grafikleri.png dosyasına kaydedildi.")

if __name__ == "__main__":
    # Required for Windows multiprocessing
    multiprocessing.freeze_support()
    run_benchmark()
