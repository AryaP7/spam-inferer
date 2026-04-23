"""Download the UCI SMS Spam Collection into this directory."""
import io
import os
import urllib.request
import zipfile

URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip'
DEST = os.path.dirname(__file__)


def main():
    print("Downloading SMS Spam Collection...")
    with urllib.request.urlopen(URL) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(DEST)
    print(f"Done — saved to {DEST}/SMSSpamCollection")


if __name__ == '__main__':
    main()
