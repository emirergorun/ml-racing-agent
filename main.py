import argparse
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description="Highway-Env Proje Yönetim Paneli")
    
    parser.add_argument("--env", type=str, default="highway", help="Ortam adı")
    parser.add_argument("--mode", type=str, required=True, 
                        choices=["untrained", "half_train", "half_test", "full_train", "full_test"],
                        help="Çalıştırma modu")

    args = parser.parse_args()

    # HATA ÇÖZÜMÜ: Mod isimlerini dosya isimlerine eşliyoruz
    mode_to_file = {
        "untrained": f"{args.env}_untrained_test",
        "half_train": f"{args.env}_half_train",
        "half_test": f"{args.env}_half_test",
        "full_train": f"{args.env}_full_train",
        "full_test": f"{args.env}_full_test"
    }

    target_script = mode_to_file[args.mode]
    
    # Python modülü yolu: örn. highway.highway_untrained_test
    module_path = f"{args.env}.{target_script}"
    
    try:
        # Alt süreci başlat
        subprocess.run([sys.executable, "-m", module_path], check=True)
    except subprocess.CalledProcessError:
        print(f"\n [!] Hata: {module_path} bulunamadı veya çalışırken hata verdi.")
        print(f" Lütfen '{args.env}/' klasöründe '{target_script}.py' dosyası olduğundan emin olun.")
    except Exception as e:
        print(f"\n [!] Beklenmedik hata: {e}")

if __name__ == "__main__":
    main()