# scripts/download_data.py
import urllib.request, zipfile, os

os.makedirs("data", exist_ok=True)
urllib.request.urlretrieve(
    "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
    "data/ml-latest-small.zip"
)
with zipfile.ZipFile("data/ml-latest-small.zip") as z:
    z.extractall("data/")
print("Done")