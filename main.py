import pandas as pd
import numpy as np
import tkinter as tk
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import ta
import threading
import time
import pickle
import os
from tkinter import ttk, scrolledtext
from datetime import datetime, timedelta
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from sklearn.ensemble import RandomForestClassifier
from decimal import Decimal, ROUND_DOWN
from collections import deque
# 1. DÜZELTME: Client importunu en üste çektik, çökme riskini engelledik.
from binance.client import Client 

# --- AYARLAR ---
SCAN_COUNT = 50 
MAX_TRADES = 2
RESOLUTION = "1h"
BLACKLIST = ["FDUSDUSDT", "UUSDT", "USDSUSDT", "USDEUSDT", "BFUSDUSDT", "USDCUSDT", "USDTUSDT", "USD1USDT", "USDPUSDT", "RLUSDUSDT", "XUSDUSDT", "TUSDUSDT", "BIANRENSHENGUSDT", "EURUSDT"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- YEDEK KORUMA ---
TRADE_AMOUNT = 25 

# API Anahtarları (Burayı kendi anahtarlarınla doldur)
API_KEY = "apin" 
API_SECRET = "secret" 
TELEGRAM_BOT_TOKEN = "bot" 
TELEGRAM_CHAT_ID = id

DOSYA_KILIDI = threading.Lock()
POSITION_LOCK = threading.Lock() 

MODEL_PATH = os.path.join(BASE_DIR, "scikit_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "trading_history.pkl")
PPO_MODEL_PATH = os.path.join(BASE_DIR, "ppo_model.zip")

class QuantumTradingEnv(gym.Env):
    def __init__(self):
        super(QuantumTradingEnv, self).__init__()
        self.action_space = spaces.Discrete(2)
        # 🎯 GENİŞLETME: Girdi boyutunu 6'dan 8'e çıkardık (ADX, CHOP, RSI, MFI ve diğerleri için)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32)
        self.state = np.zeros(8, dtype=np.float32)
        self.current_reward = 0.0  
        self.step_count = 0
        self.max_steps = 50
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        # 🎯 GENİŞLETME: Sıfırlama matrisi artık 8'lik temiz oda
        self.state = np.zeros(8, dtype=np.float32)
        return self.state.copy(), {}

    def step(self, action):
        self.step_count += 1
        reward = float(self.current_reward) if action == 1 else 0.0
        terminated = self.step_count >= self.max_steps
        truncated = False
        return self.state.copy(), float(reward), terminated, truncated, {}
        
    def update_state(self, new_state):
        # NaN koruması aynen duruyor (Yapay zekanın kör olmasını engeller)
        new_state = np.nan_to_num(new_state, nan=0.0, posinf=0.0, neginf=0.0)
        arr = np.array(new_state, dtype=np.float32).flatten()
        
        # 🎯 8'Lİ KORUMA MOTORU: Gelen veriler 8 boyuta göre güvenle hizalanır
        if arr.shape[0] == 8:
            self.state = arr
        elif arr.shape[0] < 8:
            padded = np.zeros(8, dtype=np.float32)
            padded[:arr.shape[0]] = arr
            self.state = padded
        else:
            self.state = arr[:8]

class SniperV9_Stable:
    def __init__(self, root):
        self.root = root
        self.root.title("🤖 AI OPTUNA V 2.4 - Azizim")
        self.root.geometry("1450x950")
        self.root.configure(bg="#000000")
        
        self.positions = {}
        self.cooldowns = {} 
        self.is_running = True
        self.only_whitelist_mode = tk.BooleanVar(value=False) 
        self.test_mode = tk.BooleanVar(value=True) # Varsayılan: Simülasyon Aktif
        self.timeframe_var = tk.StringVar(value="1h") # Varsayılan 1 saat
        self.timeframe_var.trace_add("write", lambda *args: self.log(f"⏱️ Periyod Değiştirildi: [ {self.timeframe_var.get()} ] Moduna Anlık Geçiş Yapıldı!"))
        self.min_volume_var = tk.StringVar(value="3")
        self.min_volume_var.trace_add("write", lambda *args: self.log(f"📊 Minimum Hacim Limiti Değiştirildi: [ {self.min_volume_var.get().strip()} Milyon $ ]") if self.min_volume_var.get().strip().isdigit() else None)
        self.learn_counter = 0 
        self.rf_counter = 0
        self.htf_cache = {}
        self.buy_lock = set()
        self.rl_buffer = deque(maxlen=128)
        self.session = requests.Session()
        
        retry = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504]
        )
        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

        self.client = self.init_binance_client()
        self.setup_ui()
        
        # 🎯 OPTUNA PARAMETRELERİ
        self.coin_database = {
            "DOT": {
                'w_len': 30, 'wma_signal_period': 29, 'stop_loss_pct': 0.01, 
                'atrMult': 2.3, 'atrLen': 22, 'mfiLen': 8, 'mfiLimit': 49, 
                'fisherLen': 6, 'fisher_trigger_level': 0.0, 'chopLen': 18, 'chopLimit': 45
            },
            "ALGO": {
                'w_len': 32, 'wma_signal_period': 27, 'stop_loss_pct': 0.01, 
                'atrMult': 2.5, 'atrLen': 19, 'mfiLen': 9, 'mfiLimit': 52, 
                'fisherLen': 11, 'fisher_trigger_level': 0.0, 'chopLen': 11, 'chopLimit': 48
            },
            "SUI": {
                'w_len': 25, 'wma_signal_period': 13, 'stop_loss_pct': 0.01, 
                'atrMult': 1.4, 'atrLen': 12, 'mfiLen': 7, 'mfiLimit': 46, 
                'fisherLen': 18, 'fisher_trigger_level': 0.0, 'chopLen': 18, 'chopLimit': 46
            },
            "XLM": {
                'w_len': 18, 'wma_signal_period': 15, 'stop_loss_pct': 0.01, 
                'atrMult': 2.3, 'atrLen': 13, 'mfiLen': 12, 'mfiLimit': 43, 
                'fisherLen': 7, 'fisher_trigger_level': 0.0, 'chopLen': 5, 'chopLimit': 45
            },   
            "DOGE": {
                'w_len': 16, 'wma_signal_period': 12, 'stop_loss_pct': 0.01, 
                'atrMult': 1.2, 'atrLen': 12, 'mfiLen': 9, 'mfiLimit': 51, 
                'fisherLen': 5, 'fisher_trigger_level': 0.0, 'chopLen': 9, 'chopLimit': 57
            },
            "ETH": {
                'w_len': 45, 'wma_signal_period': 10, 'stop_loss_pct': 0.01, 
                'atrMult': 1.4, 'atrLen': 18, 'mfiLen': 18, 'mfiLimit': 50, 
                'fisherLen': 16, 'fisher_trigger_level': 0.0, 'chopLen': 7, 'chopLimit': 63
            },
            "ADA": {
                'w_len': 21, 'wma_signal_period': 18, 'stop_loss_pct': 0.01, 
                'atrMult': 1.9, 'atrLen': 16, 'mfiLen': 8, 'mfiLimit': 49, 
                'fisherLen': 8, 'fisher_trigger_level': 0.0, 'chopLen': 17, 'chopLimit': 51
            },
            "LINK": {
                'w_len': 15, 'wma_signal_period': 11, 'stop_loss_pct': 0.01, 
                'atrMult': 1.7, 'atrLen': 22, 'mfiLen': 15, 'mfiLimit': 46, 
                'fisherLen': 15, 'fisher_trigger_level': 0.0, 'chopLen': 8, 'chopLimit': 62
            },   
            "BNB": {
                'w_len': 16, 'wma_signal_period': 15, 'stop_loss_pct': 0.01, 
                'atrMult': 2.2, 'atrLen': 13, 'mfiLen': 21, 'mfiLimit': 43, 
                'fisherLen': 18, 'fisher_trigger_level': 0.0, 'chopLen': 7, 'chopLimit': 55
            },   
            "XRP": {
                'w_len': 19, 'wma_signal_period': 13, 'stop_loss_pct': 0.01, 
                'atrMult': 2.1, 'atrLen': 15, 'mfiLen': 9, 'mfiLimit': 43, 
                'fisherLen': 10, 'fisher_trigger_level': 0.0, 'chopLen': 11, 'chopLimit': 45    
            }
        }
        self.default_params = {
            'w_len': 44, 'wma_signal_period': 15, 'stop_loss_pct': 0.02, 'atrMult': 2.2, 
            'atrLen': 14, 'mfiLen': 14, 'mfiLimit': 49, 'fisherLen': 6, 
            'fisher_trigger_level': 0.0, 'chopLen': 14, 'chopLimit': 64
        }

        # --- AI MODELLERİ ---
        # 🎯 Yeni 8 boyutlu akıllı ortamı ayağa kaldırıyoruz
        self.env = QuantumTradingEnv()

        try:
            if os.path.exists(PPO_MODEL_PATH):
                # Önemli Not: Eğer eski 6 boyutlu kayıtlı model varsa, girdi boyutu değiştiği için 
                # PPO.load hata fırlatabilir. Eğer hata verirse alttaki except bloğu otomatik devreye girer
                # ve modeli 8 boyuta göre tertemiz sıfırdan yeniden kurarak sistemi hatasız başlatır abi!
                self.model_rl = PPO.load(PPO_MODEL_PATH, env=self.env)
                self.log("📂 PPO modeli diskten yüklendi.")
            else:
                self.model_rl = PPO("MlpPolicy", self.env, verbose=0)
                self.log("🆕 Yeni 8 Boyutlu PPO modeli oluşturuldu.")
        except Exception as e:
            self.log(f"⚠️ PPO yükleme hatası (Boyut Güncelleniyor): {e}")
            self.model_rl = PPO("MlpPolicy", self.env, verbose=0)

        self.classifier = RandomForestClassifier(n_estimators=100)
        self.is_classifier_trained = False
        self.historical_data = self.load_history()
        self.check_initial_train()

        self.log("🚀 Sistem Aktif: PPO Momentum'u, Scikit İstatistikleri koruyor.")
        self.send_telegram_message("🤖 *AI OPTUNA V 2.4* başlatıldı Azizim!")
        
        threading.Thread(target=self.engine, daemon=True).start()

    def init_binance_client(self):
        try:
            # 2. DÜZELTME: Gerçek hesapta boş key koruması
            if not self.test_mode.get() and (API_KEY == "api key" or API_SECRET == "secret"):
                self.log("❌ HATA: Gerçek hesap moduna geçildi ama API Key/Secret tanımlanmadı!")
                return None
            return Client(API_KEY, API_SECRET, testnet=self.test_mode.get())
        except Exception as e:
            self.log(f"⚠️ API İstemci Hatası: {e}")
            return None

    def switch_mode_alert(self):
        """
        🔄 Modlar arası geçişi arka plan döngüsüyle tam senkronize eden güvenli motor
        """
        # 1. ADIM: Hafızayı ve kilitleri ne olursa olsun temizle
        with POSITION_LOCK:
            self.positions.clear()
            self.buy_lock.clear()
        
        # 2. ADIM: Arayüzü güvenli temizle (Eski modun coinleri ekrandan silinsin)
        self.root.after(0, lambda: [self.radar.delete(child) for child in self.radar.get_children()])
        
        # 3. ADIM: Hangi moda geçildiğini tespit et
        is_whitelist = self.only_whitelist_mode.get()
        mod_turu = "Whitelist" if is_whitelist else "Genel Scan"
        hesap_turu = "SİMÜLASYON" if self.test_mode.get() else "GERÇEK HESAP"
        
        self.log(f"🔄 Mod Değiştirildi: Şu an [{mod_turu}] - [{hesap_turu}] modundasınız. Hafıza sıfırlandı.")
        self.send_telegram_message(f"🔄 *Mod Değiştirildi:* Şu an *[{mod_turu}] - [{hesap_turu}]* modundasınız.")

        # 4. ADIM: 🎯 CRITICAL REFRESH - SEMBOL LİSTESİNİ VE ARKA PLANI ZORUNLU YENİLE
        try:
            # Eğer botta genel sembol listesini güncelleyen bir fonksiyon varsa tetikle
            if hasattr(self, 'load_symbols'):
                self.load_symbols()
            elif hasattr(self, 'update_symbols_list'):
                self.update_symbols_list()
                
            # Eğer arka plandaki thread havuzu veya bayrağı durdurulup açılması gerekiyorsa:
            # (Örn: Scan moduna geçildiğinde whitelist sınırını kaldırmak için sembol havuzunu sıfırlıyoruz)
            if not is_whitelist:
                # Genel scan moduna geçildiğinde aktif taranacak listeyi tüm listeye eşitle
                if hasattr(self, 'all_symbols') and hasattr(self, 'active_symbols'):
                    self.active_symbols = self.all_symbols.copy()
                    
            # Ağ istemcisini arka planda sessizce tazele
            yeni_client = self.init_binance_client()
            if yeni_client is not None:
                self.client = yeni_client
                
        except Exception as e:
            self.log(f"⚠️ Mod geçişi sonrası sembol havuzu yenileme uyarısı: {e}")


    def toggle_whitelist_only_mode(self):
        """
        📋 Sadece Whitelist tarama modunu açıp kapatan akıllı mekanizma
        """
        import threading

        if not self.is_running:
            self.log("⚠️ Bot DURDURULDU modundayken tarama modu değiştirilemez. Önce BAŞLAT butonuna basın.")
            return

        # 1. ADIM: Orijinal Tkinter BooleanVar yapısını tetikle
        if hasattr(self, 'only_whitelist_mode'):
            current_state = self.only_whitelist_mode.get()
            self.only_whitelist_mode.set(not current_state)
            is_whitelist = self.only_whitelist_mode.get()
        else:
            if not hasattr(self, 'whitelist_only_mode'):
                self.whitelist_only_mode = False
            self.whitelist_only_mode = not self.whitelist_only_mode
            is_whitelist = self.whitelist_only_mode

        # 2. ADIM: Radar tablosundaki renk etiketleri için UI Tanımlaması
        self.radar.tag_configure('updated', background='#f1c40f', foreground='black')  
        self.radar.tag_configure('breakout', background='#2ecc71', foreground='white') 

        # 3. ADIM: Ağır Tarama İşlemlerini Arka Plana Atacak Fonksiyon
        def async_mode_trigger(symbol_text):
            try:
                self.force_manual_trade(symbol_text)
                
                if is_whitelist:
                    self.send_telegram_message("📋 *[MOD DEĞİŞTİRİLDİ]*\nBot şu andan itibaren sadece Whitelist coinlerini tarayacak.")
                else:
                    self.send_telegram_message("🌐 *[MODU DEĞİŞTİRİLDİ]*\nBot genel piyasa tarama (Scan) moduna geri döndü.")
            except Exception as thread_err:
                self.log(f"⚠️ Mod geçiş tetikleme hatası: {thread_err}")

        # 4. ADIM: Mod Değişimine Göre Arayüzü Güncelle
        symbol_to_scan = self.manual_symbol_entry.get()

        # Thread güvenliği için UI temizliğini ana thread'e paslıyoruz
        self.root.after(0, lambda: [self.radar.delete(child) for child in self.radar.get_children()])

        if is_whitelist:
            self.btn_manual.config(text="📋 MOD: SADECE WHITELIST", bg="#2ecc71", fg="white")
            self.log("🎯 Tarama Modu Değiştirildi: Şu anda SADECE Whitelist üzerindeki coinler taranıyor!")
        else:
            self.btn_manual.config(text="🌐 MOD: TÜM PİYASA (SCAN)", bg="#34495e", fg="white")
            self.log("🌐 Tarama Modu Değiştirildi: Genel piyasa (Scan + Whitelist) taraması aktif.")
            
        # 🚀 Ağır işi arka plana fırlatıyoruz
        threading.Thread(target=async_mode_trigger, args=(symbol_to_scan,), daemon=True).start()


    def load_history(self):
        import os
        import pickle
        if os.path.exists(DATA_PATH):
            try:
                with DOSYA_KILIDI:
                    with open(DATA_PATH, 'rb') as f: 
                        data = pickle.load(f)
                        self.log("📂 Trading geçmişi başarıyla yüklendi.")
                        return data
            except Exception as e:
                self.log(f"❌ load_history hatası: {e}")
                return []
        return []

    def check_initial_train(self):
        if len(self.historical_data) >= 50:
            self.train_scikit()

    def train_scikit(self):
        """
        🧠 Scikit-Learn Random Forest Eğitim Motoru (Boyut Koruma Filtreli)
        """
        import numpy as np
        try:
            # 💡 KRİTİK FİLTRE: Geçmiş veriler içinden sadece tam olarak 8 boyutlu olanları al
            # Böylece eski hatalı listeler veya boş diziler eğitimi çökertemez
            valid_trades = [d for d in self.historical_data if d.get('features') is not None and len(d['features']) == 8]

            if len(valid_trades) < 50:
                self.log(f"⚠️ Scikit eğitimi atlandı. Eğitime uygun 8 boyutlu işlem sayısı yetersiz ({len(valid_trades)}/50).")
                self.is_classifier_trained = False
                return

            X = np.array([d['features'] for d in valid_trades], dtype=np.float32)
            y = np.array([d['outcome'] for d in valid_trades], dtype=np.int32)

            if len(np.unique(y)) < 2:
                self.log("⚠️ Scikit eğitimi atlandı. Yeterli sınıf çeşitliliği (hem Kar hem Zarar işlemi) yok.")
                self.is_classifier_trained = False
                return

            self.classifier.fit(X, y)
            self.is_classifier_trained = True
            self.log(f"🧠 Scikit-Learn Modeli {len(valid_trades)} adet 8 boyutlu işlem verisiyle başarıyla eğitildi.")
        except Exception as e:
            self.log(f"❌ train_scikit hatası: {e}")
            self.is_classifier_trained = False
    

    def setup_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background="#0a0a0a", foreground="#FFFFFF", fieldbackground="#0a0a0a", rowheight=25, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", background="#1a1a1a", foreground="#00FF9D", font=("Segoe UI", 9, "bold"))
        
        self.top_bar = tk.Frame(self.root, bg="#111111", height=60)
        self.top_bar.pack(fill="x", side="top", padx=5, pady=5)
        
        self.mode_check = tk.Checkbutton(
            self.top_bar, text="SİMÜLASYON MODU", variable=self.test_mode, 
            bg="#111111", fg="#00FF9D", selectcolor="#000", 
            font=("Segoe UI", 9, "bold"), command=self.switch_mode_alert
        )
        self.mode_check.pack(side="left", padx=20)
        
        tk.Button(self.top_bar, text="▶ BAŞLAT", command=self.start_bot, bg="#006600", fg="white", width=12, font=("Segoe UI", 8)).pack(side="left", padx=5)
        tk.Button(self.top_bar, text="⏹ DURDUR", command=self.stop_bot, bg="#660000", fg="white", width=12, font=("Segoe UI", 8)).pack(side="left", padx=5)

        # 📋 YENİLENMİŞ TARAMA MODU VE MANUEL LİSTE PANELİ
        manual_panel = tk.LabelFrame(
            self.root, 
            text=" ⚙️ Stratejik Tarama Modu Ayarları ", 
            padx=10, 
            pady=8, 
            bg="#0d0d0d", 
            fg="#00FF9D", 
            font=("Segoe UI", 9, "bold")
        )
        manual_panel.pack(side="top", fill="x", padx=5, pady=2)

        lbl_manual = tk.Label(
            manual_panel, 
            text="Coin Adı Yaz (Örn: ETH, LINK,):", 
            bg="#0d0d0d", 
            fg="#ffffff", 
            font=("Segoe UI", 8)
        )
        lbl_manual.pack(side="left", padx=5)

        # 🔥 GERİ GELEN KUTU: Botun hata vermesini önleyen ve coinleri okuduğu yer
        self.manual_symbol_entry = tk.Entry(
            manual_panel, 
            width=70, 
            bg="#1a1a1a", 
            fg="#ffffff", 
            insertbackground="white", 
            font=("Segoe UI", 9, "bold")
        )
        self.manual_symbol_entry.pack(side="left", padx=5)
        self.manual_symbol_entry.insert(0, "DOT, ALGO, SUI, XLM, DOGE, ETH, ADA, LINK, XRP, BNB, SOL, AVAX")  
        # ⏱️ DİNAMİK ZAMAN DİLİMİ SEÇİM KUTUSU
        tk.Label(manual_panel, text="⏱️ Periyot:", bg="#0d0d0d", fg="#00FF9D", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=5)
        self.timeframe_combo = ttk.Combobox(manual_panel, textvariable=self.timeframe_var, values=["5m", "15m", "1h", "4h"], width=6, state="readonly")
        self.timeframe_combo.pack(side=tk.LEFT, padx=5)
        # 📊 DİNAMİK HACİM LİMİTİ KUTUSU
        tk.Label(manual_panel, text="📊 Min Hacim (Milyon $):", bg="#0d0d0d", fg="#00FF9D", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=5)
        self.min_volume_entry = tk.Entry(
            manual_panel, 
            textvariable=self.min_volume_var, 
            width=5, 
            bg="#1a1a1a", 
            fg="#ffffff", 
            insertbackground="white", 
            font=("Segoe UI", 9, "bold"),
            justify="center"
        )
        self.min_volume_entry.pack(side=tk.LEFT, padx=5)
        # 🎯 AKILLI MOD DEĞİŞTİRME BUTONU
        self.btn_manual = tk.Button(
            manual_panel, 
            text="🌐 MOD: TÜM PİYASA (SCAN + WHITELIST)", 
            command=self.toggle_whitelist_only_mode, 
            bg="#34495e", 
            fg="white", 
            font=("Segoe UI", 9, "bold"),
            activebackground="#1a252f",
            activeforeground="#ffffff",
            cursor="hand2",
            bd=1,
            relief="groove"
        )
        self.btn_manual.pack(side="right", padx=10, fill="y", expand=True) 

        self.main_paned = tk.PanedWindow(self.root, orient=tk.VERTICAL, bg="#222", sashwidth=10)
        self.main_paned.pack(fill="both", expand=True)

        self.upper_frame = tk.Frame(self.main_paned, bg="#000000")
        
        # 🎯 SÜTUNLAR GENİŞLETİLDİ: ADX, CHOP, RSI, MFI ARTIK AYRI AYRI SÜTUNLARDA!
        cols = ("sym", "prc", "chg", "vol", "adx", "chop", "rsi", "mfi", "status")
        self.radar = ttk.Treeview(self.upper_frame, columns=cols, show="headings")
        self.radar.add_tag = getattr(self.radar, 'tag_configure', None) # Emniyet
        
        self.radar.tag_configure('updated', background='#332b00', foreground='#FFCC00')
        self.radar.tag_configure('breakout', background='#1b5e20', foreground='#00FF9D') 
        self.radar.tag_configure('warning', background='#4a148c', foreground='#FFFFFF') 
        self.radar.tag_configure('far_yak', background='#333333', foreground='#FFCC00')   
        
        # Sütun Başlıkları ve Genişlik Ayarları (9 Sütun Tasarımı)
        headers = ["SEMBOLLER", "FİYAT", "DEĞİŞİM", "HACİM", "ADX", "CHOP", "RSI", "MFI", "DURUM"]
        widths = [100, 100, 90, 90, 70, 70, 70, 70, 160]
        
        for col, h, w in zip(cols, headers, widths):
            self.radar.heading(col, text=h)
            self.radar.column(col, width=w, anchor="center")
            
        self.radar.pack(fill="both", expand=True, padx=5, pady=5)
        self.main_paned.add(self.upper_frame, minsize=150)
        
        self.lower_pane = tk.PanedWindow(self.main_paned, orient=tk.VERTICAL, bg="#222", sashwidth=8)
        self.trades_frame = tk.Frame(self.lower_pane, bg="#000000")
        t_cols = ("sym", "fiyat", "entry", "highest", "stop", "pnl")
        self.trades = ttk.Treeview(self.trades_frame, columns=t_cols, show="headings", height=5)
        for col, h in zip(t_cols, ["COIN", "GİRİŞ", "FİYAT", "ZİRVE", "D. STOP", "K/Z %"]):
            self.trades.heading(col, text=h)
            self.trades.column(col, width=140, anchor="center")
        self.trades.pack(fill="both", expand=True, padx=5, pady=5)
        self.trades.tag_configure('green_mode', background='#1b5e20', foreground='#00FF9D')
        self.trades.tag_configure('red_mode', background='#4a0000', foreground='#FF4444')
        
        self.log_splitter = tk.PanedWindow(self.lower_pane, orient="horizontal", bd=0, bg="#1a1a1a", sashwidth=6)
        self.log_box = scrolledtext.ScrolledText(self.log_splitter, bg="#000", fg="#00FF9D", font=("Consolas", 10), width=60)
        self.trade_log = scrolledtext.ScrolledText(self.log_splitter, bg="#000", fg="#FFCC00", font=("Consolas", 10, "bold"), width=40)

        self.trade_log.tag_configure("profit", foreground="#00FF00") 
        self.trade_log.tag_configure("loss", foreground="#FF4444")   
        self.trade_log.tag_configure("buy", foreground="#FFD700")
        
        self.log_splitter.add(self.log_box, stretch="always")
        self.log_splitter.add(self.trade_log, stretch="never") 

        self.lower_pane.add(self.trades_frame, minsize=150)
        self.lower_pane.add(self.log_splitter, minsize=100)
        self.main_paned.add(self.lower_pane, stretch="always")

    def update_radar_smart(self, coin_data):
        """
        🎯 GÜVENLİ RADAR GÜNCELLEME MOTORU (Item Not Found Korumalı)
        """
        try:
            symbol = coin_data['sym']
            item_id = None
            for child in self.radar.get_children():
                if self.radar.item(child)['values'][0] == symbol:
                    item_id = child
                    break
            
            # 🎯 YENİLENMİŞ 9'LU VERİ AKTARIMI (Sütunlar Sırasıyla Oturuyor)
            new_values = (
                symbol, 
                coin_data['prc'], 
                f"%{coin_data['chg']}", 
                coin_data['vol'], 
                coin_data['adx'], 
                coin_data['chop'], 
                coin_data['rsi'], 
                coin_data['mfi'], 
                coin_data['status']
            )

            if item_id:
                # 🛡️ GÜVENLİK KİLİDİ: Satırın tabloda hala var olduğundan emin oluyoruz
                if self.radar.exists(item_id):
                    old_status = self.radar.item(item_id)['values'][8] # 9. sıradaki durum kontrolü
                    
                    self.radar.item(item_id, values=new_values, tags=('updated',))
                    
                    # Lambda içindeki renklendirmelere de güvenli varlık kontrolü ekledik
                    self.root.after(800, lambda lid=item_id: self.radar.item(lid, tags=()) if self.radar.exists(lid) else None)
                    
                    if str(coin_data['status']) != str(old_status):
                        self.radar.item(item_id, tags=('far_yak',))
                        self.root.after(1000, lambda lid=item_id: self.radar.item(lid, tags=()) if self.radar.exists(lid) else None)
                        
                    if "✅" in str(coin_data['status']):
                        self.radar.item(item_id, tags=('breakout',))
            else:
                self.radar.insert('', 'end', values=new_values)
                
        except Exception as e:
            self.log(f"⚠️ update_radar_smart anlık tablo güncelleme hatası pas geçildi: {e}")

    def clear_stale_coins(self, current_symbols):
        """
        🧹 Listeden çıkan bayat coinleri tablodan güvenle silen motor
        (9'lu sütun düzenine göre endeks 8 olarak güncellendi)
        """
        for child in self.radar.get_children():
            row_values = self.radar.item(child)['values']
            # Orijinal radarda durum (status) kolonu 9. sıradadır (yani Python endeksi 8'dir)
            if row_values[0] not in current_symbols and "✅" not in str(row_values[8]):
                self.radar.delete(child)        
      
    def log(self, msg, *args, **kwargs):
        timestamp = datetime.now().strftime("%H:%M:%S")
        full_msg = f"[{timestamp}] {msg}"
        print(full_msg) 
        if hasattr(self, 'log_box'):
            self.root.after(0, lambda: self._safe_log_insert(full_msg))

    def _safe_log_insert(self, msg_to_insert):
        try:
            if int(self.log_box.index('end-1c').split('.')[0]) > 500:
                self.log_box.delete('1.0', '2.0')
            self.log_box.insert(tk.END, msg_to_insert + "\n")
            self.log_box.see(tk.END)
        except Exception as e:
            print(f"⚠️ Arayüz güncelleme hatası: {e}")
        
    def _trim_trade_log(self):
        try:
            if int(self.trade_log.index('end-1c').split('.')[0]) > 300:
                self.trade_log.delete('1.0', '2.0')
        except Exception as e:
            print(f"Trade log temizleme hatası: {e}")            

    def start_bot(self): 
        if not self.is_running:
            self.is_running = True
            self.log("🟢 Bot Başlatıldı.")
            self.send_telegram_message("🟢 *[BAŞLATILDI]*\nSistem analizlere devam ediyor.")

    def stop_bot(self): 
        if self.is_running:
            self.is_running = False
            self.log("🔴 Bot Durduruldu.")
            self.send_telegram_message("🔴 *[DURDURULDU]*\nYeni işlem açılmayacak.")

    def send_telegram_message(self, message):
        if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
            message = str(message() if callable(message) else message)
            def _send():
                url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
                payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown"}
                for attempt in range(3):
                    try:
                        response = self.session.post(url, json=payload, timeout=10)
                        if response.status_code == 400 and "bad request" in response.text.lower():
                            payload.pop("parse_mode", None)
                            response = self.session.post(url, json=payload, timeout=10)
                        response.raise_for_status()
                        return 
                    except Exception as e:
                        if attempt == 2: self.log(f"🌐 Telegram başarısız: {e}")
                        time.sleep(2)
            threading.Thread(target=_send, daemon=True).start()

    # 🔥 BACKTEST SEYİR DEFTERİYLE SENKRONİZE EDİLMİŞ GÜVENLİ İNDİKATÖR BLOĞU
    # ==============================================================================

    # --- WMA (Weighted Moving Average) ---
    def calc_wma(self, prices, period):
        import numpy as np
        try:
            length = len(prices)
            if length < period: return [0.0] * length
            arr = np.array(prices, dtype=float)
            wma_res = np.zeros(length)
            weights = np.arange(1, period + 1)
            w_sum = weights.sum()
            for i in range(length):
                if i < period - 1: continue
                wma_res[i] = np.dot(arr[i - period + 1:i + 1], weights) / w_sum
            return wma_res.tolist()
        except Exception as e:
            self.log(f"⚠️ calc_wma hatası: {e}"); return [0.0] * len(prices)

    def calculate_wma(self, prices, period): 
        return self.calc_wma(prices, period)
    
    def calculate_adx(self, df, period=14):
        try:
            if df is None or len(df) < period:
                return pd.Series(20.0, index=range(period))
            df = df.copy()
            df['up'] = df['h'].diff()
            df['down'] = -df['l'].diff()
            df['+dm'] = np.where((df['up'] > df['down']) & (df['up'] > 0), df['up'], 0)
            df['-dm'] = np.where((df['down'] > df['up']) & (df['down'] > 0), df['down'], 0)
            tr = pd.concat([df['h'] - df['l'], abs(df['h'] - df['c'].shift(1)), abs(df['l'] - df['c'].shift(1))], axis=1).max(axis=1)
            atr = tr.ewm(span=period, adjust=False).mean()
            atr = np.where(atr == 0, 0.00001, atr) 
            plus_di = 100 * (df['+dm'].ewm(span=period, adjust=False).mean() / atr)
            minus_di = 100 * (df['-dm'].ewm(span=period, adjust=False).mean() / atr)
            di_sum = np.where((plus_di + minus_di) == 0, 0.00001, plus_di + minus_di)
            dx = 100 * abs(plus_di - minus_di) / di_sum
            adx_series = dx.ewm(span=period, adjust=False).mean().fillna(20.0)
            return adx_series
        except Exception:
            return pd.Series(25.0, index=range(len(df) if df is not None else 14))

    def calculate_rsi_ema(self, series, period=14):
        delta = series.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
        if len(avg_loss) == 0 or avg_loss.iloc[-1] == 0 or np.isnan(avg_loss.iloc[-1]):
            return 100.0
        return 100 - (100 / (1 + (avg_gain.iloc[-1] / avg_loss.iloc[-1])))

    # --- MFI (Money Flow Index - Backtest Korumalı) ---
    def calc_mfi(self, high_prices, low_prices, close_prices, volume_list, period):
        import numpy as np
        try:
            length = len(close_prices)
            if length < period: return [50.0] * length
            high_arr, low_arr, close_arr, vol_arr = np.array(high_prices, dtype=float), np.array(low_prices, dtype=float), np.array(close_prices, dtype=float), np.array(volume_list, dtype=float)
            typical_price = (high_arr + low_arr + close_arr) / 3.0
            raw_money_flow = typical_price * vol_arr
            pos_flow, neg_flow = np.zeros(length), np.zeros(length)
            for i in range(1, length):
                if typical_price[i] > typical_price[i - 1]: pos_flow[i] = raw_money_flow[i]
                elif typical_price[i] < typical_price[i - 1]: neg_flow[i] = raw_money_flow[i]
            mfi = np.zeros(length)
            for i in range(length):
                if i < period: continue
                pos_sum = np.sum(pos_flow[i - period + 1:i + 1])
                neg_sum = np.sum(neg_flow[i - period + 1:i + 1])
                if neg_sum == 0: neg_sum = 0.001
                mfi[i] = 100.0 - (100.0 / (1.0 + pos_sum / neg_sum))
            return mfi.tolist()
        except Exception as e:
            self.log(f"⚠️ calc_mfi hatası: {e}"); return [50.0] * len(close_prices)

    def calculate_mfi(self, high_prices, low_prices, close_prices, volume_list, period):
        return self.calc_mfi(high_prices, low_prices, close_prices, volume_list, period)

    def calculate_momentum(self, df, period=5):
        if len(df) < period: return 0.0
        return ((df['c'].iloc[-1] - df['c'].iloc[-period]) / df['c'].iloc[-period]) * 100

    # --- ATR (Average True Range - Backtest EWM Mantığı) ---
    def calc_atr(self, high_prices, low_prices, close_prices, period):
        import numpy as np
        try:
            length = len(close_prices)
            if length < period: return [0.0] * length
            high_arr, low_arr, close_arr = np.array(high_prices, dtype=float), np.array(low_prices, dtype=float), np.array(close_prices, dtype=float)
            tr = np.zeros(length)
            tr[0] = high_arr[0] - low_arr[0]
            for i in range(1, length):
                tr[i] = max(high_arr[i] - low_arr[i], abs(high_arr[i] - close_arr[i - 1]), abs(low_arr[i] - close_arr[i - 1]))
            atr = np.zeros(length)
            alpha = 1.0 / period
            atr[period - 1] = np.mean(tr[:period])
            for i in range(period, length):
                atr[i] = alpha * tr[i] + (1.0 - alpha) * atr[i - 1]
            return atr.tolist()
        except Exception as e:
            self.log(f"⚠️ calc_atr hatası: {e}"); return [0.0] * len(close_prices)

    def calculate_atr(self, high_prices, low_prices, close_prices, period):
        return self.calc_atr(high_prices, low_prices, close_prices, period)

    # 🚨 Eski DataFrame tabanlı ATR çağrıları varsa patlamasın diye köprü:
    def calculate_atr_from_df(self, df, period):
        try:
            # Eğer kod bir yerlerde df paslayıp bu fonksiyonu arıyorsa hata vermeden doğru ATR'yi döner
            h = df['high'].tolist()
            l = df['low'].tolist()
            c = df['close'].tolist()
            return self.calc_atr(h, l, c, period)
        except Exception as e:
            self.log(f"⚠️ calculate_atr_from_df köprü hatası: {e}"); return [0.0]
        
    # --- CHOPPINESS INDEX (Backtest Korumalı Mantık) ---
    def calc_chop(self, high_prices, low_prices, close_prices, period):
        import numpy as np
        try:
            length = len(close_prices)
            if length < period: return [50.0] * length
            high_arr, low_arr, close_arr = np.array(high_prices, dtype=float), np.array(low_prices, dtype=float), np.array(close_prices, dtype=float)
            tr = np.zeros(length)
            tr[0] = high_arr[0] - low_arr[0]
            for i in range(1, length):
                tr[i] = max(high_arr[i] - low_arr[i], abs(high_arr[i] - close_arr[i - 1]), abs(low_arr[i] - close_arr[i - 1]))
            chop = np.zeros(length)
            for i in range(length):
                if i < period - 1: continue
                tr_sum = np.sum(tr[i - period + 1:i + 1])
                price_range = np.max(high_arr[i - period + 1:i + 1]) - np.min(low_arr[i - period + 1:i + 1])
                if price_range < 0.001: price_range = 0.001
                chop[i] = 100.0 * np.log10(tr_sum / price_range) / np.log10(period)
            return chop.tolist()
        except Exception as e:
            self.log(f"⚠️ calc_chop hatası: {e}"); return [50.0] * len(close_prices)

    def calculate_chop(self, high_prices, low_prices, close_prices, period):
        return self.calc_chop(high_prices, low_prices, close_prices, period)    
        
    def calc_fisher(self, high_prices, low_prices, close_prices, period=9):
        """
        🔥 BACKTEST SİSTEMİYLE %100 UYUMLU TRADINGVIEW TARZI FISHER TRANSFORM
        Backtestteki matematiksel katsayılar ve mantık birebir canlıya uyarlanmıştır.
        """
        import numpy as np
        try:
            length = len(close_prices)
            if length < period:
                return [0.0] * length

            # Listeleri hız ve kolaylık için numpy array'e çeviriyoruz
            high_arr = np.array(high_prices, dtype=float)
            low_arr = np.array(low_prices, dtype=float)
            close_arr = np.array(close_prices, dtype=float)

            val_series = np.zeros(length)
            fish_series = np.zeros(length)

            # Rolling Max ve Min hesaplamaları (Backtestteki rolling mekanizması)
            highest_f = np.zeros(length)
            lowest_f = np.zeros(length)
            
            for i in range(length):
                if i < period - 1:
                    continue
                highest_f[i] = np.max(high_arr[i - period + 1:i + 1])
                lowest_f[i] = np.min(low_arr[i - period + 1:i + 1])

            # Fisher döngüsü (Senin backtestteki for döngünün birebir aynısı)
            for i in range(length):
                if i < period: 
                    continue
                
                denom = highest_f[i] - lowest_f[i]
                if denom < 0.001:
                    denom = 0.001
                
                # 🔥 Backtestteki formülün aynısı: 0.66 * ((close - low) / denom - 0.5) + 0.67 * val[i-1]
                # Not: Backtest kodundaki 0.66 ve 0.67 katsayıları TradingView orijinal kuralıdır.
                current_val = 0.66 * ((close_arr[i] - lowest_f[i]) / denom - 0.5) + 0.67 * val_series[i-1]
                
                # Sınırlandırma (clipping)
                if current_val > 0.999: current_val = 0.999
                if current_val < -0.999: current_val = -0.999
                val_series[i] = current_val
                
                # 🔥 Backtest logaritmik hesaplama ve 0.5 düzeltmesi
                denom_log = 1.0 - current_val
                if denom_log < 0.001:
                    denom_log = 0.001
                    
                fish_series[i] = 0.5 * np.log((1.0 + current_val) / denom_log) + 0.5 * fish_series[i-1]

            return fish_series.tolist()
            
        except Exception as e:
            self.log(f"⚠️ calc_fisher (Backtest Modu) hesaplama hatası: {e}")
            return [0.0] * len(close_prices)
    
    def floor_to_step(self, value, step):
        value = Decimal(str(value))
        step = Decimal(str(step))
        return (value / step).to_integral_value(rounding=ROUND_DOWN) * step    

    def execute_market_buy(self, sym, price):
        from decimal import Decimal

        # 1. KİLİT KONTROLÜ: Kilidi sadece pozisyon sayısını güvenli okumak için aç/kapat yapıyoruz (API gecikmeleri botu dondurmasın)
        with POSITION_LOCK:
            open_positions_count = len(self.positions)
            available_slots = max(1, MAX_TRADES - open_positions_count)
            if open_positions_count >= MAX_TRADES:
                return False

        # Simülasyon / Test Modu Kontrolü
        if self.test_mode.get():
            sim_trade_amount = 100.0 / available_slots
            self.log(f"🔮 [SİM-ALIM]: {sym} | Tutar: ${sim_trade_amount:.2f} | Fiyat: {price:.6f}")
            self.send_telegram_message(f"🔮 *[SİMÜLASYON ALIM]*\nCoin: `{sym}`\nTutar: `${sim_trade_amount:.2f}`\nFiyat: {price:.6f}")
            return True

        if self.client is None:
            self.client = self.init_binance_client()
        if self.client is None:
            return False

        try:
            # Canlı cüzdan bakiyesi sorgulama
            account = self.client.get_account()
            usdt_balance = Decimal(next((b['free'] for b in account['balances'] if b['asset'] == 'USDT'), '0'))

            # Kullanılabilir slot miktarına göre bütçe bölüştürme (%98 emniyet payı ile)
            trade_amount = (usdt_balance * Decimal('0.98')) / Decimal(str(available_slots))
            if trade_amount < Decimal('11'):
                self.log(f"🚨 Yetersiz USDT! Mevcut: ${usdt_balance:.2f} | İstenen Slot Başı: ${trade_amount:.2f}")
                return False

            # Binance Lot Filtre Kurallarını Çekme
            info = self.client.get_symbol_info(sym)
            lot_filter = next(f for f in info['filters'] if f['filterType'] == 'LOT_SIZE')
            step_size = Decimal(lot_filter['stepSize'])

            raw_qty = trade_amount / Decimal(str(price))
            quantity = self.floor_to_step(raw_qty, step_size)

            if quantity <= 0:
                self.log(f"🚨 {sym} için hesaplanan lot miktarı sıfır veya geçersiz. Alım iptal.")
                return False

            # CANLI MARKET BUY EMİR GÖNDERİMİ
            order = self.client.create_order(
                symbol=sym,
                side='BUY',
                type='MARKET',
                quantity=str(quantity)
            )

            self.log(f"🔥 [ALINDI]: {sym} | Tutar: ${trade_amount:.2f} | Fiyat: {price}")
            self.send_telegram_message(f"🔥 *[CANLI ALIM]*\nCoin: `{sym}`\nTutar: `${trade_amount:.2f}`\nFiyat: {price:.6f}")
            return True

        except Exception as e:
            self.log(f"❌ Alım Hatası ({sym}): {e}")
            return False


    def execute_market_sell(self, sym, pnl):
        from decimal import Decimal
        import time

        current_time = time.strftime("%H:%M:%S")

        # Simülasyon / Test Modu Çıkış Yönetimi
        if self.test_mode.get():
            tag = "profit" if pnl >= 0 else "loss"
            status_text = "SİM-KAR: " if pnl >= 0 else "SİM-ZARAR:"
            emoji = "💰" if pnl >= 0 else "☠️"
            
            formatted_sym = f"{sym:<9}"
            trade_msg = f"[{current_time}] {emoji} {status_text} {formatted_sym} | PNL: %{pnl:.2f}\n"
            
            self.root.after(0, lambda m=trade_msg, t=tag: self.trade_log.insert("end", m, t))
            self.root.after(0, lambda: self.trade_log.see("end"))
            
            self.log(f"🔮 [SİM-SATIŞ]: {sym} | PNL: %{pnl:.2f}")
            self.send_telegram_message(f"🔮 *[SİMÜLASYON SATIŞ]*\nCoin: `{sym}`\nKar/Zarar: %{pnl:.2f}")
            
            with POSITION_LOCK:
                self.cooldowns[sym] = time.time()
            return True

        if self.client is None:
            self.client = self.init_binance_client()
        if self.client is None:
            return False

        try:
            asset = sym.replace("USDT", "")
            balance = self.client.get_asset_balance(asset=asset)
            if balance is None:
                return True

            qty_raw = Decimal(str(balance['free']))
            if qty_raw <= 0:
                return True

            info = self.client.get_symbol_info(sym)
            lot_filter = next(f for f in info['filters'] if f['filterType'] == 'LOT_SIZE')
            step_size = Decimal(lot_filter['stepSize'])

            qty = self.floor_to_step(qty_raw, step_size)

            if qty <= 0:
                return True

            # CANLI MARKET SELL EMİR GÖNDERİMİ
            order = self.client.create_order(
                symbol=sym,
                side='SELL',
                type='MARKET',
                quantity=str(qty)
            )

            with POSITION_LOCK:
                self.cooldowns[sym] = time.time()

            # Canlı mod loglama ve arayüz hizalaması
            tag = "profit" if pnl >= 0 else "loss"
            status_text = "CANLI-KAR: " if pnl >= 0 else "CANLI-ZARAR:"
            emoji = "💰" if pnl >= 0 else "☠️"
            
            formatted_sym = f"{sym:<9}"
            trade_msg = f"[{current_time}] {emoji} {status_text} {formatted_sym} | PNL: %{pnl:.2f}\n"
            
            self.root.after(0, lambda m=trade_msg, t=tag: self.trade_log.insert("end", m, t))
            self.root.after(0, lambda: self.trade_log.see("end"))
            
            self.log(f"{emoji} [CANLI-SATIŞ]: {sym} | PNL: %{pnl:.2f}")
            self.send_telegram_message(f"{emoji} *[CANLI SATIŞ]*\nCoin: `{sym}`\nKar/Zarar: %{pnl:.2f}")
            return True

        except Exception as e:
            self.log(f"❌ Satış Hatası ({sym}): {e}")
            return False

    def check_strategy_scan(self, sym, price):
        try:
            import pandas as pd
            import numpy as np
            
            # 🛠️ 1. COİN BAZLI VERİTABANINDAN AYARLARI ÇEK
            base_asset = sym.replace("USDT", "").upper()
            p = self.coin_database.get(base_asset, self.default_params)

            # 🛠️ 2. BİNANCE İÇİN INTERVAL FORMATI DÜZELTME (Dinamik Arayüz Periyodu)
            chosen_tf = self.timeframe_var.get()
            binance_resolution = chosen_tf
            if binance_resolution.isdigit():
                binance_resolution = f"{binance_resolution}m"

            # 🌐 3. BİNANCE'DEN VERİ ÇEKME
            url = f"https://api.binance.com/api/v3/klines?symbol={sym}&interval={binance_resolution}&limit=200"
            res = self.session.get(url, timeout=5).json()
            
            if not res or not isinstance(res, list) or (isinstance(res, dict) and "code" in res) or len(res) < 50:
                return False, 50.0, "Veri Eksik", np.zeros(8, dtype=np.float32), 1.0, 0.0

            # 📊 4. LİSTELERİ HAZIRLAMA
            high_prices = [float(x[2]) for x in res]
            low_prices = [float(x[3]) for x in res]
            close_prices = [float(x[4]) for x in res]
            volume_list = [float(x[5]) for x in res]

            # 🕯️ 5. MUM DURUMLARI VE BREAKOUT ANALİZLERİ (Kapanmış Mum Odaklı)
            # Aziz Abi Kuralı: Canlı gürültü yok, her şey kapanmış muma ([-2]) göre!
            last_close = close_prices[-2]       # Son kapanmış mumun kapanışı
            prev_close = close_prices[-3]       # Bir önceki kapanmış mumun kapanışı
            
            # Son kapanmış mumun yeşil olup olmadığı kontrolü
            is_green_candle = last_close > float(res[-2][1]) # open price of [-2]
            highest_of_past = max(close_prices[-12:-2])
            any_breakout = last_close > highest_of_past
            healthy_breakout = any_breakout and is_green_candle
            recent_change = ((last_close - prev_close) / prev_close) * 100

            # 📈 6. BACKTEST MATEMATİĞİNE UYGUN İNDİKATÖR HESAPLAMALARI
            wma_series = self.calc_wma(close_prices, p['w_len'])
            sig_period = p.get('wma_signal_period', p['w_len'])
            wma_signal_series = self.calc_wma(close_prices, sig_period)
            
            # Kapanmış muma ([-2]) çekildi 
            wma_val = wma_series[-2]
            wma_sig_val = wma_signal_series[-2]
            is_trending = last_close > wma_val

            # RSI Hesaplaması
            import ta
            df_rsi = pd.DataFrame({'close': close_prices})
            rsi_s = ta.momentum.rsi(df_rsi['close'], window=p.get('rsi_period', 14))
            rsi_val = rsi_s.iloc[-2] if not pd.isna(rsi_s.iloc[-2]) else 50.0

            # ADX Hesaplaması
            df_adx = pd.DataFrame({'high': high_prices, 'low': low_prices, 'close': close_prices})
            adx_s = ta.trend.adx(df_adx['high'], df_adx['low'], df_adx['close'], window=14)
            adx_val = adx_s.iloc[-2] if not pd.isna(adx_s.iloc[-2]) else 20.0

            # Serilerin hesaplanması
            atr_series = self.calc_atr(high_prices, low_prices, close_prices, p['atrLen'])
            fish_series = self.calc_fisher(high_prices, low_prices, close_prices, p['fisherLen'])
            chop_series = self.calc_chop(high_prices, low_prices, close_prices, p['chopLen'])
            mfi_series = self.calc_mfi(high_prices, low_prices, close_prices, volume_list, p['mfiLen'])

            # Son kesinleşmiş değerlerin ([-2]) alınması
            atr_value = atr_series[-2]
            fisher_val = fish_series[-2]
            fisher_prev = fish_series[-3]
            chop_val = chop_series[-2]
            mfi_val = mfi_series[-2]

            # Koşul Kontrolleri
            is_mfi_ok = mfi_val > p['mfiLimit']
            is_fisher_ok = fisher_val > fisher_prev 
            is_market_trending = chop_val < p['chopLimit']

            short_vol = np.mean(volume_list[-6:-1]) # Kapanmış son 5 mum
            long_vol = np.mean(volume_list[-21:-1]) # Kapanmış son 20 mum
            vol_ratio = (short_vol / long_vol) if long_vol > 0 else 1.0

            # 🧠 YAPAY ZEKA ÖZELLİK VEKTÖRÜ (8 ÇEVREYE GENİŞLETİLDİ)
            # İlk 6 elemanın sırası milim bozulmadı, sonuna 2 yeni akıllı parametre eklendi!
            scikit_features = np.array([
                float(rsi_val),
                float(adx_val),
                float(mfi_val),
                float(fisher_val),
                float(chop_val),
                float(vol_ratio),
                float(wma_val),       # İndis 6
                float(wma_sig_val)    # İndis 7
            ], dtype=np.float32)

            # Sinyal Puanlaması
            score = 0
            if is_trending: score += 2
            if last_close > wma_sig_val: score += 2
            if is_mfi_ok: score += 2
            if is_fisher_ok: score += 2
            if is_market_trending: score += 2

            # --- 🚀 NİHAİ SİNYAL MOTORU ---
            final_signal = (score >= 8) and is_trending and (recent_change < 15)

            # --- 🤖 ETH BAZLI AKILLI AI FİLTRESİ ---
            if final_signal:
                is_pure_rally = False
                try:
                    eth_res = self.session.get(
                        f"https://api.binance.com/api/v3/klines?symbol=ETHUSDT&interval={binance_resolution}&limit=4",
                        timeout=5
                    ).json()
                    if eth_res and len(eth_res) >= 3:
                        eth_close = float(eth_res[-2][4])  # Son kapanan mum fiyatı
                        eth_prev = float(eth_res[-3][4])   # Bir önceki kapanan mum fiyatı
                        eth_change = ((eth_close - eth_prev) / eth_prev) * 100
                        
                        if eth_change >= 3.0:
                            is_pure_rally = True
                except Exception as eth_err:
                    is_pure_rally = False

                if is_pure_rally:
                    stat = f"✅ ETH RALLİ ONAYI ({score}/10)"
                else:
                    if self.is_classifier_trained:
                        rf_pred = self.classifier.predict([scikit_features])[0]
                        if rf_pred == 0:
                            final_signal = False
                            stat = "❌ AI (RF) Engelledi"
                        
                    if final_signal: 
                        rl_pred, _ = self.model_rl.predict(scikit_features, deterministic=True)
                        if rl_pred == 0:
                            final_signal = False
                            stat = "❌ AI (PPO) Engelledi"

            # Durum metni belirleme
            if final_signal:
                stat = f"✅ ONAY ({score}/10)" 
            elif score >= 6:
                stat = f"🔥 Puan:{score}"
            elif not healthy_breakout:
                stat = "🕯️ Fitil Tuzağı"
            elif not is_trending:
                stat = f"📉 Trend Altı (WMA {p['w_len']})"
            elif recent_change >= 15:
                stat = "🚀 Aşırı Pump"
            elif not is_green_candle:
                stat = "🔴 Mum Kırmızı"
            else:
                stat = f"⚠️ Zayıf Sinyal ({score}/10)"

            return final_signal, rsi_val, stat, scikit_features, vol_ratio, atr_value
            
        except Exception as e:
            self.log(f"❌ check_strategy_scan hatası: {e}")
            return False, 50.0, "Hata", np.zeros(8, dtype=np.float32), 1.0, 0.0

    def check_strategy_whitelist(self, sym, price):
        try:
            import pandas as pd
            import numpy as np
            import ta
            
            base_asset = sym.replace("USDT", "").upper()
            p = self.coin_database.get(base_asset, self.default_params)

            chosen_tf = self.timeframe_var.get()
            binance_resolution = chosen_tf
            if binance_resolution.isdigit():
                binance_resolution = f"{binance_resolution}m"

            url = f"https://api.binance.com/api/v3/klines?symbol={sym}&interval={binance_resolution}&limit=200"
            res = self.session.get(url, timeout=5).json()

            if not res or not isinstance(res, list) or (isinstance(res, dict) and "code" in res) or len(res) < 50:
                return False, 50.0, "Veri Eksik", np.zeros(8, dtype=np.float32), 1.0, 0.0

            high_prices = [float(x[2]) for x in res]
            low_prices = [float(x[3]) for x in res]
            close_prices = [float(x[4]) for x in res]
            volume_list = [float(x[5]) for x in res]

            close = close_prices[-2]       
            prev_close = close_prices[-3]
            is_green_candle = close > float(res[-2][1])
            recent_change = ((close - prev_close) / prev_close) * 100

            wma_series = self.calc_wma(close_prices, p['w_len'])
            wma_val = wma_series[-2]

            df_rsi = pd.DataFrame({'close': close_prices})
            rsi_s = ta.momentum.rsi(df_rsi['close'], window=p.get('rsi_period', 14))
            rsi_val = rsi_s.iloc[-2] if not pd.isna(rsi_s.iloc[-2]) else 50.0

            df_adx = pd.DataFrame({'high': high_prices, 'low': low_prices, 'close': close_prices})
            adx_s = ta.trend.adx(df_adx['high'], df_adx['low'], df_adx['close'], window=14)
            adx_val = adx_s.iloc[-2] if not pd.isna(adx_s.iloc[-2]) else 20.0

            fish_series = self.calc_fisher(high_prices, low_prices, close_prices, p['fisherLen']) 
            chop_series = self.calc_chop(high_prices, low_prices, close_prices, p['chopLen'])
            mfi_series = self.calc_mfi(high_prices, low_prices, close_prices, volume_list, p['mfiLen'])
            atr_series = self.calc_atr(high_prices, low_prices, close_prices, p['atrLen'])

            fish_now = fish_series[-2]     
            fish_prev = fish_series[-3]    
            ci_val = chop_series[-2]       
            mfi_val = mfi_series[-2]       
            atr_val = atr_series[-2]       

            # 📊 SCAN MODU İLE BİREBİR AYNI HACİM FORMÜLÜ (0.9x Çelişkisi Çözüldü!)
            short_vol = np.mean(volume_list[-6:-1])
            long_vol = np.mean(volume_list[-21:-1])
            vol_ratio = (short_vol / long_vol) if long_vol > 0 else 1.0

            # Strateji Kontrolü
            final_signal = (
                close > wma_val
                and fish_now > fish_prev
                and ci_val < p['chopLimit']
                and mfi_val > p['mfiLimit']
                and (recent_change < 15.0)
            )

            # 🎯 TANK GİBİ STANDART METİN OK KONTROLÜ (fish_now > fish_prev kuralına bağlıdır)
            ok_simgesi = "[+]" if fish_now > fish_prev else "[-]"
            
            if final_signal:
                stat = "✅ WHITELIST ONAY"
            elif close <= wma_val:
                stat = f"📊 WMA ALT F:{fish_now:.2f}{ok_simgesi}"
            elif mfi_val <= p['mfiLimit']:
                stat = f"💰 MFI ZAYIF F:{fish_now:.2f}{ok_simgesi}"
            elif ci_val >= p['chopLimit']:
                stat = f"🌪️ CHOP YÜKSEK F:{fish_now:.2f}{ok_simgesi}"
            elif fish_now <= fish_prev:
                stat = f"🐟 FISHER AŞAĞI F:{fish_now:.2f}{ok_simgesi}"
            else:
                stat = f"⚠️ BEKLE F:{fish_now:.2f}{ok_simgesi}"
                
            if recent_change >= 15.0:
                final_signal = False
                stat = f"🚀 Aşırı Pump F:{fish_now:.2f}{ok_simgesi}"

            scikit_features = np.array([
                float(rsi_val), float(adx_val), float(mfi_val),
                float(fish_now), float(ci_val), float(vol_ratio),
                float(wma_val), float(wma_val)
            ], dtype=np.float32)

            return final_signal, rsi_val, stat, scikit_features, vol_ratio, atr_val

        except Exception as e:
            self.log(f"❌ whitelist hata: {e}")
            return False, 50.0, "Hata", np.zeros(8, dtype=np.float32), 1.0, 0.0
        
    def force_manual_trade(self, manual_symbols_text):
        """
        🎯 YENİ NESİL AKILLI TARAMA MOTORU (8 Boyutlu Engine Yapısına Tam Uyumlu)
        Buton yeşildeyse sadece kutudaki coinleri backtest kurallarıyla tarar ve alır.
        """
        import time
        import numpy as np

        try:
            if not self.is_running:
                self.log("⚠️ Bot DURDURULDU modundayken tarama yapılamaz. Önce BAŞLAT butonuna basın.")
                return

            # Kutudan coinleri ayıkla, temizle ve senkronize et
            for child in self.radar.get_children():
                row_sym = self.radar.set(child, "sym")
                pure_sym = row_sym.replace("USDT", "") # Karşılaştırma için temizle
                
                with POSITION_LOCK:
                    has_position = row_sym in self.positions
                
                # Sadece elinde pozisyon yoksa VE şu an kutuya yazdığın güncel listede yoksa tablodan sil!
                manual_list = [s.strip().upper() for s in manual_symbols_text.split(",") if s.strip()]

                if (not has_position) and (pure_sym not in manual_list):
                    self.radar.delete(child)

            symbols = [s.strip().upper() for s in manual_symbols_text.split(",") if s.strip()]
            if not symbols:
                self.log("⚠️ Tarama kutusu boş! Lütfen coin adı yazın (Örn: ETH, LINK).")
                return

            # MOD KONTROLÜ: Ana engine fonksiyonundaki Tkinter değişken yapısıyla %100 uyum
            is_whitelist_mode = False
            if hasattr(self, 'only_whitelist_mode'):
                is_whitelist_mode = self.only_whitelist_mode.get()

            for sym in symbols:
                if not sym.endswith("USDT"):
                    sym += "USDT"

                # COOLDOWN VE KİLİT KONTROLLERİ (Engine kurallarıyla birebir eşleşme)
                with POSITION_LOCK:
                    in_cooldown = sym in getattr(self, 'cooldowns', {}) and (time.time() - self.cooldowns[sym] < 300)
                    has_position = sym in self.positions
                    is_locked = sym in self.buy_lock
                    current_pos_count = len(self.positions)

                # Eğer coin zaten elimizde varsa tarama yapmaya gerek yok
                if has_position:
                    continue

                # Cooldown süresi dolmadıysa pas geç
                if in_cooldown:
                    self.log(f"⏳ {sym} cooldown süresinde (5 dk), tarama atlandı.")
                    continue

                # Maksimum pozisyon sayısına ulaşıldıysa işlem açma
                if current_pos_count >= MAX_TRADES:
                    self.log(f"⚠️ Maksimum pozisyon limitine ulaşıldı ({MAX_TRADES}). Alım yapılamaz.")
                    break

                # Canlı Anlık Fiyat Kontrolü
                try:
                    res = self.session.get(f"https://api.binance.com/api/v3/ticker/price?symbol={sym}", timeout=5).json()
                    if 'price' not in res:
                        continue
                    price = float(res['price'])
                except Exception as api_err:
                    self.log(f"⚠️ {sym} fiyatı Binance'den alınamadı: {api_err}")
                    continue

                # STRATEJİ KONTROLÜ: Buton durumuna göre ilgili strateji fonksiyonunu tetikle
                if is_whitelist_mode:
                    is_buy, rsi_val, stat, feat, vol_ratio_val, atr_val = self.check_strategy_whitelist(sym, price)
                else:
                    is_buy, rsi_val, stat, feat, vol_ratio_val, atr_val = self.check_strategy_scan(sym, price)

                # Radar UI (Arayüz Tablosunu) Canlı Güncelle
                row_data = (sym, f"{price:.4f}", "Tarama", f"{vol_ratio_val:.2f}", "---", f"{rsi_val:.1f}", stat)
                
                # Mevcut radar tablosunda var mı kontrol et
                existing_radar = {self.radar.set(child, "sym"): child for child in self.radar.get_children()}
                
                if sym in existing_radar:
                    item_id = existing_radar[sym]
                    
                    # 💡 1. AŞAMA: Sayıları güncelle ve ANINDA SARI FARI YAK!
                    self.root.after(0, lambda i=item_id, r=row_data: self.radar.item(i, values=r, tags=('far_yak',)))
                    
                    # 💡 2. AŞAMA: 300 milisaniye sonra farı söndür, durumu rengine göre güncelle
                    if is_buy:
                        self.root.after(300, lambda i=item_id, r=row_data: self.radar.item(i, values=r, tags=('breakout',)))
                    else:
                        self.root.after(300, lambda i=item_id, r=row_data: self.radar.item(i, values=r, tags=('normal_mode',)))
                        
                else:
                    # Tabloda coin ilk defa listeleniyorsa sıfırdan ekle
                    tag_mode = 'breakout' if is_buy else 'normal_mode'
                    self.root.after(0, lambda r=row_data, t=tag_mode: self.radar.insert("", "end", values=r, tags=(t,)))

                # 🚀 ALIM ONAYI GELDİYSE EMRE GİT VE POZİSYON HAFIZASINI OLUŞTUR
                if is_buy and not is_locked:
                    self.log(f"⚡ {sym} Strateji Onayı Verdi! Sinyal Durumu: {stat} | Alım deneniyor...")
                    if self.execute_market_buy(sym, price):
                        adx_at_entry_val = float(feat[1]) if (feat is not None and len(feat) > 1) else 20.0
                        base_asset = sym.replace("USDT", "").upper()
                        params = self.coin_database.get(base_asset, self.default_params)
                        
                        # %100 Backtest Uyumlu Dinamik Stop Seviyeleri Girişi
                        atr_multiplier = params.get('atrMult', params.get('atr_multiplier', 2.0))
                        initial_t_stop = price - (atr_val * atr_multiplier)
                        hard_stop = price * (1.0 - params.get('stop_loss_pct', 0.01))

                        # Güvenli özellik kopyası oluşturma (Boş liste hatası engellendi, daima 8 boyut akar)
                        safe_feat = np.array(feat).copy() if feat is not None else np.zeros(8)

                        with POSITION_LOCK:
                            self.positions[sym] = {
                                "entry": price,
                                "highest": price,
                                "stop": max(initial_t_stop, hard_stop),   
                                "t_stop": max(initial_t_stop, hard_stop), 
                                "atr": atr_val,          
                                "features": safe_feat,
                                "rsi_at_entry": rsi_val,
                                "vol_at_entry": float(vol_ratio_val),
                                "adx_at_entry": adx_at_entry_val,
                                "entry_features_ppo": safe_feat.copy()
                            }
                            self.buy_lock.add(sym) # Kilitle
                            
                        self.log(f"🛒 {sym} Başarıyla Alındı! Giriş: {price} | İlk ATR Stop: {self.positions[sym]['t_stop']:.4f}")

        except Exception as e:
            # Mod geçişlerinde satırlar silindiği için "not found" hatası normaldir, 
            # sistemi kilitlememesi için sadece kritik hataları logluyoruz.
            if "not found" not in str(e):
                self.log(f"❌ Akıllı Tarama Motoru Hatası: {e}")


    def engine(self):
        import requests  # Güvenli ağ hatası yönetimi için local import
        while True:
            if not self.is_running: 
                time.sleep(1)
                continue
            try:
                # 📊 Açık pozisyonları güvenli şekilde güncelle
                self.update_trades()
                
                raw_input = self.manual_symbol_entry.get().upper()
                whitelist_symbols = set([x.strip() + "USDT" for x in raw_input.split(',') if x.strip()])

                url = "https://scanner.tradingview.com/crypto/scan"
                payload = {
                    "filter": [
                        {"left": "exchange", "operation": "equal", "right": "BINANCE"},
                        {"left": "name", "operation": "match", "right": "USDT$"},
                        {"left": "change", "operation": "greater", "right": -1.3},     
                        {"left": "change", "operation": "less", "right": 10.1},
                        {"left": "relative_volume_10d_calc", "operation": "greater", "right": 1.0}                     
                    ],
                    "columns": ["name", "close", "change", "volume", "relative_volume_10d_calc"], 
                    "range": [0, SCAN_COUNT], 
                    "sort": {"sortBy": "relative_volume_10d_calc", "sortOrder": "desc"}, 
                    "resolution": self.timeframe_var.get() # 🎯 Sabit RESOLUTION yerine arayüzden geleni basıyoruz!
                }
                                        
                try:
                    btc = self.session.get("https://api.binance.com/api/v3/ticker/24hr?symbol=BTCUSDT", timeout=5).json()
                    if float(btc.get("priceChangePercent", 0)) <= -3.5:
                        self.log("🚨 BTC sert düşüşte! Alımlar askıya alındı...")
                        time.sleep(30)
                        continue
                except Exception as btc_err:
                    self.log("⚠️ BTC durumu alınamadı, piyasa koruması geçici olarak atlanıyor.")
                    
                data = []
                
                # ==============================================================================
                # 🎯 MODLAR TAM SENKRONİZE VE EKSİKSİZ ÇALIŞIYOR
                # ==============================================================================
                only_whitelist = self.only_whitelist_mode.get()
                current_mode_str = "WHITELIST" if only_whitelist else "SCAN"
                
                # 🧠 AKILLI MOD LOGU: Sadece mod ilk defa açıldığında veya değiştirildiğinde BİR KERE yazar!
                if not hasattr(self, 'last_logged_mode') or self.last_logged_mode != current_mode_str:
                    self.last_logged_mode = current_mode_str
                    if only_whitelist:
                        self.log(f"🚀 SADECE WHITELIST MODU AKTİF | {len(whitelist_symbols)} coin taranıyor...")
                    else:
                        self.log("🌐 TÜM PİYASA MODU AKTİF: Hacimliler (Scan) + Whitelist")

                if only_whitelist:
                    # 🧼 KRİTİK TEMİZLİK: Tarama listesinde eski Scan modundan kalan çöpler kalmasın diye
                    if hasattr(self, 'current_scan_symbols'):
                        self.current_scan_symbols = list(whitelist_symbols)
                    for sym in whitelist_symbols:
                        try:
                            url_24h = f"https://api.binance.com/api/v3/ticker/24hr?symbol={sym}"
                            r = self.session.get(url_24h, timeout=5).json()
                            time.sleep(0.05) # Hızlı tarama için rate limit ayarı

                            if "symbol" not in r:
                                continue
                            
                            data.append({
                                "d": [
                                    sym, 
                                    float(r.get("lastPrice", 0)), 
                                    float(r.get("priceChangePercent", 0)), 
                                    float(r.get("volume", 0)), 
                                    1.0
                                ]
                            })
                        except Exception:
                            continue
                else:
                    # Önce TradingView'den piyasayı çekelim
                    resp = self.session.post(url, json=payload, timeout=15).json()
                    tv_data = resp.get("data", []) if resp else []
                    
                    # Çekilen TV verilerini ana listeye ekle ve hangi coinlerin geldiğini kaydet
                    fetched_symbols = set()
                    for item in tv_data:
                        data.append(item)
                        if item.get("d") and len(item["d"]) > 0:
                            fetched_symbols.add(item["d"][0])
                    
                    # ⚡ Whitelist'teki coinlerden TV listesine giremeyenleri el ile döngüye sokup zorla ekliyoruz!
                    for sym in whitelist_symbols:
                        if sym not in fetched_symbols:
                            try:
                                url_24h = f"https://api.binance.com/api/v3/ticker/24hr?symbol={sym}"
                                r = self.session.get(url_24h, timeout=5).json()
                                data.append({
                                    "d": [
                                        sym, 
                                        float(r.get("lastPrice", 0)), 
                                        float(r.get("priceChangePercent", 0)), 
                                        float(r.get("volume", 0)), 
                                        1.0 # Varsayılan bağıl hacim
                                    ]
                                })
                            except Exception:
                                continue
                    
                if not data:
                    self.log("📡 Pusu kriterlerine uygun coin bulunamadı. Yeniden taranıyor...")
                    time.sleep(15)
                    continue

                current_scan_symbols = []
                
                for item in data:
                    d = item.get("d", [])
                    if len(d) < 5: continue
                    
                    sym = str(d[0]).replace("BINANCE:", "").split(".")[0]
                    if sym in BLACKLIST: continue

                    # 🔴 COOLDOWN KONTROLÜ
                    with POSITION_LOCK:
                        in_cooldown = sym in getattr(self, 'cooldowns', {}) and (time.time() - self.cooldowns[sym] < 1800)
                    if in_cooldown:
                        continue  # 1/2 saat geçmediyse direkt sıradaki coine geç

                    price = float(d[1] or 0)
                    volume_val = float(d[3] or 0)  
                    usdt_volume = volume_val * price  
                    
                    # 🎯 KUTUDAN GELEN ANLIK HACİM SÜZGECİ
                    try:
                        user_volume_limit = float(self.min_volume_var.get().strip() or 5)
                        dynamic_volume_limit = user_volume_limit * 1000000
                    except Exception:
                        dynamic_volume_limit = 3000000 # Hatalı girişte emniyet olarak 3M$
                    
                    if usdt_volume < dynamic_volume_limit:
                        continue  

                    # 🎯 2. KADEME: CANLI TAHTA MAKAS (SPREAD) KONTROLÜ
                    # Alıcı ile satıcı arasındaki boşluk genişse MARKET emri kayma (slippage) yaşatır, eleriz!
                    try:
                        # Binance'ten anlık yüzeysel tahta derinliğini alıyoruz
                        depth = self.client.get_order_book(symbol=sym, limit=5)
                        bids = depth.get('bids', [])
                        asks = depth.get('asks', [])
                        
                        if bids and asks:
                            highest_bid = float(bids[0][0])
                            lowest_ask = float(asks[0][0])
                            spread_pct = ((lowest_ask - highest_bid) / highest_bid) * 100
                            
                            # Eğer makas %0.15'ten büyükse tahta boştur, riske girmeyip geçiyoruz
                            if spread_pct > 0.13:
                                continue
                    except Exception:
                        # API hatası veya ağ yavaşlığında riske girmiyoruz, coini eliyoruz
                        continue  

                    current_scan_symbols.append(sym)
                    
                    change_val = float(d[2] or 0)
                    rel_vol_val = float(d[4] or 0) 
                    
                    if self.only_whitelist_mode.get():
                        is_buy, rsi_val, stat, feat, vol_ratio_val, atr_val = self.check_strategy_whitelist(sym, price)
                    else:
                        is_buy, rsi_val, stat, feat, vol_ratio_val, atr_val = self.check_strategy_scan(sym, price)

                    with POSITION_LOCK:
                        has_position = sym in self.positions
                        is_locked = sym in self.buy_lock
                        current_pos_count = len(self.positions)

                    if is_buy and not has_position and not is_locked and current_pos_count < MAX_TRADES:
                        if self.execute_market_buy(sym, price):
                            # ADX değeri 8 boyutlu dizinin 1. endeksinde yer almaya kararlılıkla devam ediyor
                            adx_at_entry_val = float(feat[1]) if (feat is not None and len(feat) > 1) else 20.0
                            base_asset = sym.replace("USDT", "").upper()
                            params = self.coin_database.get(base_asset, self.default_params)
                            
                            # 🚀 POZİSYON HAFIZASINA HAKİKİ DEĞERLERİ BAĞLIYORUZ
                            with POSITION_LOCK:
                                self.positions[sym] = {
                                    "entry": price,
                                    "highest": price,
                                    "stop": price * (1.0 - params['stop_loss_pct']), 
                                    "t_stop": price - (atr_val * params.get('atrMult', params.get('atr_multiplier', 2.0))), 
                                    "atr": atr_val,           
                                    "features": feat.copy() if feat is not None else [], 
                                    "rsi_at_entry": rsi_display,  
                                    "chop_at_entry": chop_display,
                                    "mfi_at_entry": mfi_display,
                                    "features_len": len(feat) if feat is not None else 0,
                                    "vol_at_entry": float(vol_ratio_val) if 'vol_ratio_val' in locals() else float(rel_vol_val), 
                                    "adx_at_entry": adx_display,
                                    "entry_features_ppo": feat.copy() if feat is not None else []  
                                }
                                self.buy_lock.add(sym) 
                                    
                    # Dinamik Fiyat Formatlama
                    if price < 0.001:
                        formatted_price = f"{price:.8f}"
                    elif price < 1:
                        formatted_price = f"{price:.6f}"
                    elif price < 100:
                        formatted_price = f"{price:.4f}"
                    else:
                        formatted_price = f"{price:.2f}"
                        
                    # 🧠 GÖRÜNTÜ VE HESAPLAMA SENKRON MOTORU (MİLİMETRİK MOD EŞİTLEMESİ)
                    if self.only_whitelist_mode.get():
                        # Whitelist Modu Çıkış Senkronu
                        rsi_display  = float(rsi_val) if rsi_val is not None else 50.0
                        adx_display  = float(feat[1]) if (feat is not None and len(feat) > 1) else 20.0
                        mfi_display  = float(feat[2]) if (feat is not None and len(feat) > 2) else 50.0
                        chop_display = float(feat[4]) if (feat is not None and len(feat) > 4) else 50.0
                        rel_vol_display = f"{float(vol_ratio_val):.1f}x"
                    else:
                        # Genel Scan Modu Çıkış Senkronu (Hacimlerin 1.0x kalma hatası düzeltildi)
                        rsi_display  = float(rsi_val) if rsi_val is not None else 50.0
                        adx_display  = float(feat[1]) if (feat is not None and len(feat) > 1) else 20.0
                        mfi_display  = float(feat[2]) if (feat is not None and len(feat) > 2) else 50.0
                        # Scan modunda fonksiyondan dönen net hacim oranını doğrudan bağlıyoruz:
                        rel_vol_display = f"{float(vol_ratio_val):.1f}x" if 'vol_ratio_val' in locals() else f"{rel_vol_val:.1f}x"
                        
                        if feat is not None and len(feat) > 4:
                            chop_display = float(feat[4]) 
                        elif hasattr(self, 'calc_chop') and 'high_prices' in locals():
                            chop_list = self.calc_chop(high_prices, low_prices, close_prices, 14)
                            chop_display = chop_list[-1] if chop_list else 50.0
                        else:
                            chop_display = 50.0

                    # 🎯 RADAR UI İÇİN VERİ SÖZLÜĞÜ (Hacim ve Göstergeler İki Modda da Eşitlendi)
                    coin_data = {
                        'sym': str(sym), 
                        'prc': str(formatted_price), 
                        'chg': f"{change_val:.2f}", 
                        'vol': rel_vol_display, 
                        'adx': f"{adx_display:.1f}", 
                        'chop': f"{chop_display:.1f}", 
                        'rsi': f"{rsi_display:.1f}",
                        'mfi': f"{mfi_display:.1f}", 
                        'status': str(stat)
                    }
                    self.root.after(0, lambda d=coin_data: self.update_radar_smart(d))
                
                self.root.after(0, lambda: self.clear_stale_coins(current_scan_symbols))                                                                                                                                                                                                                                                                                                 
                
                time.sleep(15)        

            except requests.exceptions.RequestException as e:
                self.log(f"🌐 TV/Binance ağ bağlantı hatası: {e}")
                time.sleep(10)
            except Exception as e:
                self.log(f"❌ Engine ana döngü hatası: {e}")
                time.sleep(10)

    def update_trades(self):
        import requests
        import threading
        import time
        import numpy as np

        with POSITION_LOCK:
            existing_trades = {self.trades.set(child, "sym"): child for child in self.trades.get_children()}
            active_positions = list(self.positions.items())
        
        # Hayalet pozisyonları temizle
        for sym, item_id in existing_trades.items():
            if sym not in [pos[0] for pos in active_positions]:
                self.root.after(0, lambda i=item_id: self.trades.delete(i))

        # Aktif pozisyonları tara ve yönet
        for sym, p in active_positions:
            base_asset = sym.replace("USDT", "").upper()
            params = self.coin_database.get(base_asset, self.default_params)
            asset = sym.replace("USDT", "")

            try:
                # 1. Manuel Satış/Bakiye Senkronizasyonu
                if not self.test_mode.get() and hasattr(self, 'client') and self.client:
                    real_balance = 0.0
                    try:
                        balance = self.client.get_asset_balance(asset=asset)
                        if balance:
                            real_balance = float(balance['free'])
                    except Exception as bal_err:
                        self.log(f"⚠️ Bakiye kontrol hatası ({asset}): {bal_err}")
                        real_balance = 1.0 

                    if real_balance <= 0.000001: 
                        self.log(f"⚠️ {sym} manuel satılmış. Hafızadan siliniyor.")
                        with POSITION_LOCK:
                            self.positions.pop(sym, None)
                            self.buy_lock.discard(sym)
                        if sym in existing_trades:
                            self.root.after(0, lambda c=existing_trades[sym]: self.trades.delete(c))
                        continue

                # 2. Canlı Mum Verilerini Çekme
                chosen_tf = self.timeframe_var.get()
                binance_resolution = chosen_tf
                if binance_resolution.isdigit(): 
                    binance_resolution = f"{binance_resolution}m"
                
                url = f"https://api.binance.com/api/v3/klines?symbol={sym}&interval={binance_resolution}&limit=200"
                res_klines = self.session.get(url, timeout=5).json()
                
                if not res_klines or len(res_klines) < 20:
                    continue

                high_prices = [float(x[2]) for x in res_klines]
                low_prices = [float(x[3]) for x in res_klines]
                close_prices = [float(x[4]) for x in res_klines]

                curr = close_prices[-1] # Son canlı anlık fiyat
                pnl = ((curr - p['entry']) / p['entry']) * 100 if p['entry'] > 0 else 0.0
                was_sold = False
                
                # Zirve fiyat güncellemesi
                if curr > p['highest']:
                    p['highest'] = curr

                # İndikatör Hesaplamaları
                wma_series = self.calc_wma(close_prices, params['w_len'])
                fish_series = self.calc_fisher(high_prices, low_prices, close_prices, params['fisherLen'])
                atr_series = self.calc_atr(high_prices, low_prices, close_prices, params['atrLen'])

                wma_val = wma_series[-2]       
                fish_val = fish_series[-2]     
                fish_prev = fish_series[-3]    
                check_close_price = close_prices[-2]
                current_atr = atr_series[-2]

                # 💥 ACİL DURUM EMNİYET SUPABI: Sabit Sert Stop Seviyesi
                hard_stop_level = p['entry'] * (1.0 - params.get('stop_loss_pct', 0.013))

                # 🎯 DİNAMİK ATR İZ SÜREN STOP GÜNCELLEMESİ
                atr_multiplier = params.get('atrMult', params.get('atr_multiplier', 1.5))
                new_atr_stop = curr - (current_atr * atr_multiplier)
                
                if new_atr_stop > p['t_stop']:
                    p['t_stop'] = new_atr_stop

                # 🎯 YÜZDESEL İZ SÜREN STOP HESABI (%0.90 TAKİP MESAFESİ)
                max_pnl_reached = ((p['highest'] - p['entry']) / p['entry']) * 100
                if max_pnl_reached >= 1.0:
                    trailing_stop_level = p['highest'] * (1.0 - 0.009)
                    if 'dynamic_trailing_stop' not in p or trailing_stop_level > p['dynamic_trailing_stop']:
                        p['dynamic_trailing_stop'] = trailing_stop_level
                else:
                    if 'dynamic_trailing_stop' not in p:
                        p['dynamic_trailing_stop'] = 0.0

                # 🎯 TÜM STOPLARI BİRLEŞTİR VE EN YUKARIDAKİ GÜVENLİ ÇİZGİYİ SEÇ
                p['stop'] = max(hard_stop_level, p['t_stop'], p.get('dynamic_trailing_stop', 0.0))

                # 🚨 İNDİKATÖR ZAMAN KİLİDİ KONTROLÜ
                if 'buy_time_raw' not in p:
                    p['buy_time_raw'] = time.time()

                tf_lower = chosen_tf.lower()
                if 'h' in tf_lower:
                    protection_seconds = int(tf_lower.replace('h', '')) * 3600
                elif 'm' in tf_lower:
                    protection_seconds = int(tf_lower.replace('m', '')) * 60
                elif tf_lower.isdigit():
                    protection_seconds = int(tf_lower) * 60
                else:
                    protection_seconds = 3600

                elapsed_time = time.time() - p['buy_time_raw']

                # Periyot dolmadıysa Fisher ve WMA'yı kapat
                if elapsed_time < protection_seconds:
                    fisher_exit_signal = False
                    wma_exit_signal = False
                else:
                    fisher_exit_signal = fish_val < fish_prev
                    wma_exit_signal = check_close_price < wma_val

                # 🚨 NET ÇIKIŞ KONTROLLERİ
                exit_by_trailing_machinery = curr <= p['stop']
                exit_by_fisher = fisher_exit_signal
                exit_by_wma = wma_exit_signal

                exitCond = exit_by_trailing_machinery or exit_by_fisher or exit_by_wma

                if exitCond:
                    reason = "Stratejik Çıkış"
                    if exit_by_trailing_machinery: 
                        if p['stop'] == p.get('dynamic_trailing_stop', 0.0):
                            reason = f"🚀 Yüzdesel İz Süren Stop Tetiklendi! Seviye: {p['stop']:.4f}"
                        elif p['stop'] == p['t_stop']:
                            reason = f"🛡️ ATR İz Süren Stop Tetiklendi! Seviye: {p['stop']:.4f}"
                        else:
                            reason = f"💥 ACİL EMNİYET SUPABI! Sabit Stop Kesildi Seviye: {p['stop']:.4f}"

                    self.log(f"🚨 {sym} için Satış Sinyali! Neden: {reason} | PNL: %{pnl:.2f}")
                    if self.execute_market_sell(sym, pnl):
                        was_sold = True

                # 3. Satış Gerçekleştiyse Eğitim ve Hafıza Kaydı
                if was_sold:
                    outcome = 1 if pnl > 0 else 0
                    
                    with POSITION_LOCK:
                        self.buy_lock.discard(sym)
                        if pnl < 0:
                            self.cooldowns[sym] = time.time()

                    # Matematiksel Ödül Cezalandırma Modülü
                    risk_penalty = 0.0
                    if pnl < 0:
                        risk_penalty -= abs(pnl) * 0.5
                    elif 0 < pnl < 0.5:
                        risk_penalty -= 0.2
                    elif pnl > 1:
                        risk_penalty += pnl * 0.3

                    reward = pnl + risk_penalty
                    self.env.current_reward = float(reward)

                    features = p.get("features")
                    entry_features = p.get("entry_features_ppo")

                    # 🎯 YAPAY ZEKA GÜVENLİK DUVARI: Kontrolleri 8 Boyuta Senkronize Ettik!
                    is_valid_features = (
                        features is not None and
                        len(features) == 8 and
                        np.any(features)
                    )

                    is_valid_entry_features = (
                        entry_features is not None and
                        len(entry_features) == 8 and
                        np.any(entry_features)
                    )

                    # 🤖 PPO için canavar gibi 8 boyutlu deney kaydı
                    if is_valid_entry_features:
                        next_state = features if is_valid_features else entry_features
                        episode = {
                            "state": entry_features.copy(),
                            "action": 1,
                            "reward": float(reward),
                            "next_state": next_state.copy() if hasattr(next_state, "copy") else next_state,
                            "done": True
                        }
                        self.rl_buffer.append(episode)

                    # 💾 PPO MODEL KAYIT VE ARKA PLAN EĞİTİM MODÜLÜ (.zip Garantisi)
                    def run_async_training(buffer_copy):
                        try:
                            if len(buffer_copy) >= 32:
                                self.model_rl.learn(total_timesteps=32, reset_num_timesteps=False)
                                self.log("🧠 PPO Modeli yeni 8 boyutlu verilerle başarıyla eğitildi.")

                            self.model_rl.save(PPO_MODEL_PATH)
                            self.log(f"💾 PPO Modeli diskte başarıyla güncellendi -> {PPO_MODEL_PATH}.zip")
                        except Exception as train_err:
                            self.log(f"⚠️ Yapay zeka kayıt/eğitim hatası: {train_err}")

                    buffer_snapshot = list(self.rl_buffer)
                    if len(self.rl_buffer) >= 32:
                        self.rl_buffer.clear()

                    threading.Thread(target=run_async_training, args=(buffer_snapshot,), daemon=True).start()

                    self.log(f"🧠 PPO Ajan Durumu | PNL: %{pnl:.2f} | Net Ödül: {reward:.2f}")

                    if sym in existing_trades:
                        self.root.after(0, lambda c=existing_trades[sym]: self.trades.delete(c))

                    # 📊 SCIKIT (RANDOM FOREST) İÇİN 8 BOYUTLU VERİ KAYDI
                    if is_valid_features:
                        self.historical_data.append({
                            'features': features.copy(),
                            'outcome': outcome
                        })

                    if len(self.historical_data) > 3000:
                        self.historical_data = self.historical_data[-3000:]

                    try:
                        import pickle
                        with open(DATA_PATH, 'wb') as f:
                            pickle.dump(self.historical_data, f)
                    except IOError as e:
                        self.log(f"💾 Veri dosyası yazma hatası: {e}")

                    self.rf_counter += 1
                    if self.rf_counter >= 5:
                        threading.Thread(target=self.train_scikit, daemon=True).start()
                        self.rf_counter = 0

                    with POSITION_LOCK:
                        self.positions.pop(sym, None)

                    continue

                # 4. Pozisyon Yaşıyorsa UI Güncelleme Adımı
                row = (
                    sym,
                    f"{p['entry']:.6f}" if p['entry'] < 1 else f"{p['entry']:.2f}",
                    f"{curr:.6f}" if curr < 1 else f"{curr:.2f}",
                    f"{p['highest']:.6f}" if p['highest'] < 1 else f"{p['highest']:.2f}",
                    f"{p['stop']:.6f}" if p['stop'] < 1 else f"{p['stop']:.2f}",
                    f"%{pnl:.2f}"
                )        
                base_tag = 'green_mode' if pnl > 0 else 'red_mode'

                if sym in existing_trades:
                    item_id = existing_trades[sym]
                    self.root.after(0, lambda i=item_id, r=row: self.trades.item(i, values=r, tags=('updated',)))
                    self.root.after(500, lambda i=item_id, t=base_tag: self.trades.item(i, tags=(t,)))
                else:
                    self.root.after(0, lambda r=row, t=base_tag: self.trades.insert("", "end", values=r, tags=(t,)))
                    
            except requests.exceptions.RequestException as e:
                self.log(f"🌐 Takip Hatası (Binance API kesintisi) ({sym}): {e}")
            except Exception as e:
                self.log(f"❌ update_trades döngü içi hatası ({sym}): {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = SniperV9_Stable(root)
    root.mainloop()                  
        
