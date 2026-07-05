"""Scraping review aplikasi Gojek dari Google PlayStore.

Mengambil >=10.000 review berbahasa Indonesia untuk dataset analisis sentimen.
Output: dataset_gojek.csv (kolom: content, score, at, thumbsUpCount).

Jalankan: python scraping.py
"""

import pandas as pd
from google_play_scraper import Sort, reviews

APP_ID = "com.gojek.app"
TARGET = 15000           # buffer di atas syarat 10.000
BATCH = 200              # maksimum per request
OUT = "dataset_gojek.csv"


def scrape():
    collected = []
    token = None
    while len(collected) < TARGET:
        result, token = reviews(
            APP_ID,
            lang="id",
            country="id",
            sort=Sort.NEWEST,
            count=BATCH,
            continuation_token=token,
        )
        if not result:
            break  # tidak ada lagi review
        collected.extend(result)
        print(f"terkumpul {len(collected)} review...")
        if token is None:
            break  # habis
    return collected[:TARGET]


def main():
    rows = scrape()
    df = pd.DataFrame(rows)[["content", "score", "at", "thumbsUpCount"]]
    df = df.dropna(subset=["content"]).drop_duplicates(subset=["content"])
    df.to_csv(OUT, index=False)
    print(f"\nSelesai. {len(df)} review unik tersimpan ke {OUT}")
    print(df["score"].value_counts().sort_index())


if __name__ == "__main__":
    main()
