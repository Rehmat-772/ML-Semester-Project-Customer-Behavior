import os
import urllib.request

def download_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
    dest_dir = os.path.dirname(os.path.abspath(__file__))
    dest = os.path.join(dest_dir, "Online Retail.xlsx")
    
    if not os.path.exists(dest):
        print(f"Downloading from {url} to {dest}...")
        try:
            # Configure headers to mimic a browser request to avoid blocks
            opener = urllib.request.build_opener()
            opener.addheaders = [('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')]
            urllib.request.install_opener(opener)
            urllib.request.urlretrieve(url, dest)
            print("Download completed successfully!")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise e
    else:
        print("Online Retail.xlsx already exists.")

if __name__ == "__main__":
    download_data()
