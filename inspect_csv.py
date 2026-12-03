import urllib.request
import re

url = "https://physionet.org/files/bidmc/1.0.0/bidmc_csv/"
print(f"Fetching index from {url}...")
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
html = urllib.request.urlopen(req).read().decode('utf-8')
links = re.findall(r'href=["\']([^"\']+)["\']', html)
csv_files = [l for l in links if l.endswith('.csv')]
print(f"Total CSV files found: {len(csv_files)}")
print(f"First 10 CSVs: {csv_files[:10]}")
