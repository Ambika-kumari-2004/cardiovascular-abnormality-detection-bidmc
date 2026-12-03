import os
import urllib.request
import re

url = "https://physionet.org/files/bidmc/1.0.0/"
print(f"Fetching index from {url}...")
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
html = urllib.request.urlopen(req).read().decode('utf-8')

# Find all links
links = re.findall(r'href=["\']([^"\']+)["\']', html)
print(f"Total links found: {len(links)}")

# Look for zip or individual files
csv_files = [l for l in links if l.endswith('.csv') or l.endswith('.zip') or l.endswith('.tar.gz') or 'bidmc' in l]
print(f"Sample relevant links: {csv_files[:15]}")
