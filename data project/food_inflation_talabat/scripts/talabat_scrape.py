import re
import json
import time
import argparse
from datetime import datetime
from urllib.parse import urljoin, urlparse, parse_qs, urlencode, urlunparse

import requests
import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm

from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9,ar;q=0.8",
}

RESTAURANT_HREF_RE = re.compile(r"^/egypt/restaurant/\d+/")

def extract_area_id_from_area_url(area_url: str):
    m = re.search(r"/egypt/restaurants/(\d+)/", area_url)
    return m.group(1) if m else None

def ensure_aid(url: str, aid: str | None) -> str:
    if not aid:
        return url
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    if "aid" not in qs:
        qs["aid"] = [aid]
        parsed = parsed._replace(query=urlencode(qs, doseq=True))
        return urlunparse(parsed)
    return url

def parse_price(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, dict):
        for path in [
            ("value",),
            ("amount", "value"),
            ("amount",),
            ("price", "value"),
            ("price",),
            ("regularPrice", "amount", "value"),
        ]:
            cur = val
            ok = True
            for k in path:
                if isinstance(cur, dict) and k in cur:
                    cur = cur[k]
                else:
                    ok = False
                    break
            if ok:
                return parse_price(cur)
        return None
    if isinstance(val, str):
        s = val.replace(",", "").strip()
        s = re.sub(r"[^\d.]", "", s)
        try:
            return float(s) if s else None
        except ValueError:
            return None
    return None

def collect_restaurant_urls(area_url: str, max_pages: int, sleep_sec: float) -> list[str]:
    aid = extract_area_id_from_area_url(area_url)
    out = set()

    for page in range(1, max_pages + 1):
        url = area_url
        if "page=" not in area_url:
            url = area_url + ("&" if "?" in area_url else "?") + f"page={page}"

        r = requests.get(url, headers=HEADERS, timeout=30)
        if r.status_code != 200:
            break

        soup = BeautifulSoup(r.text, "lxml")
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not RESTAURANT_HREF_RE.match(href):
                continue
            full = urljoin("https://www.talabat.com", href)
            full = ensure_aid(full, aid)
            out.add(full)

        time.sleep(sleep_sec)

    return sorted(out)

def extract_next_data_json(html: str):
    soup = BeautifulSoup(html, "lxml")
    node = soup.find("script", id="__NEXT_DATA__")
    if not node or not node.string:
        return None
    try:
        return json.loads(node.string)
    except Exception:
        return None

def find_restaurant_meta(obj) -> dict:
    candidates = []
    def walk(x):
        if isinstance(x, dict):
            keys = set(x.keys())
            if "name" in keys and any(k in keys for k in ["rating","avgRating","ratingScore"]):
                candidates.append(x)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(obj)
    return candidates[0] if candidates else {}

def find_menu_categories(obj):
    wanted_keys = ["categories", "sections", "menuCategories", "menuSections"]
    def walk(x):
        if isinstance(x, dict):
            for k in wanted_keys:
                v = x.get(k)
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    if any(isinstance(e.get("items"), list) for e in v):
                        return v
            for v in x.values():
                res = walk(v)
                if res is not None:
                    return res
        elif isinstance(x, list):
            for v in x:
                res = walk(v)
                if res is not None:
                    return res
        return None
    return walk(obj)

def find_items_list(obj):
    def looks_like_item(d: dict) -> bool:
        if not isinstance(d, dict):
            return False
        if "name" not in d:
            return False
        return any(k in d for k in ["price","amount","priceValue","regularPrice"])
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "items" and isinstance(v, list) and v and isinstance(v[0], dict):
                    if sum(1 for e in v if looks_like_item(e)) >= max(1, len(v)//3):
                        return v
                res = walk(v)
                if res is not None:
                    return res
        elif isinstance(x, list):
            for v in x:
                res = walk(v)
                if res is not None:
                    return res
        return None
    return walk(obj)

def scrape_restaurant(page, restaurant_url: str, scrape_dt_iso: str):
    page.goto(restaurant_url, wait_until="networkidle", timeout=60000)
    html = page.content()

    data = extract_next_data_json(html)
    if not data:
        return []

    meta = find_restaurant_meta(data)
    restaurant_name = meta.get("name") or None
    rating = parse_price(meta.get("rating") or meta.get("avgRating") or meta.get("ratingScore"))

    rows = []

    cats = find_menu_categories(data)
    if cats:
        for c in cats:
            cat_name = c.get("name") or c.get("categoryName") or ""
            items = c.get("items") if isinstance(c.get("items"), list) else []
            for it in items:
                item_name = it.get("name") or it.get("title")
                if not item_name:
                    continue
                price = parse_price(it.get("price") or it.get("amount") or it.get("priceValue") or it.get("regularPrice"))
                if price is None:
                    continue
                rows.append({
                    "restaurant_name": restaurant_name,
                    "food_item": item_name,
                    "price": price,
                    "category": cat_name,
                    "rating": rating,
                    "scrape_date": scrape_dt_iso,
                })
        return rows

    items = find_items_list(data)
    if items:
        for it in items:
            item_name = it.get("name") or it.get("title")
            if not item_name:
                continue
            price = parse_price(it.get("price") or it.get("amount") or it.get("priceValue") or it.get("regularPrice"))
            if price is None:
                continue
            rows.append({
                "restaurant_name": restaurant_name,
                "food_item": item_name,
                "price": price,
                "category": it.get("categoryName") or it.get("category") or "",
                "rating": rating,
                "scrape_date": scrape_dt_iso,
            })
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area_url", required=True, help="Talabat area listing URL like /egypt/restaurants/<aid>/<area>?page=1")
    ap.add_argument("--pages", type=int, default=12)
    ap.add_argument("--min_rows", type=int, default=1000)
    ap.add_argument("--max_restaurants", type=int, default=150)
    ap.add_argument("--sleep", type=float, default=0.6)
    ap.add_argument("--out", default="data/raw/talabat_menu.csv")
    args = ap.parse_args()

    scrape_dt_iso = datetime.now().isoformat(timespec="seconds")

    print("[1/3] Collecting restaurant URLs…")
    rest_urls = collect_restaurant_urls(args.area_url, max_pages=args.pages, sleep_sec=args.sleep)
    print(f"Found {len(rest_urls)} restaurant URLs.")

    rows = []
    print("[2/3] Scraping menus…")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        for url in tqdm(rest_urls[:args.max_restaurants]):
            try:
                rows.extend(scrape_restaurant(page, url, scrape_dt_iso))
            except PlaywrightTimeoutError:
                continue
            except Exception:
                continue
            if len(rows) >= args.min_rows:
                break
        browser.close()

    df = pd.DataFrame(rows)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["restaurant_name","food_item","price","scrape_date"])
    df = df[df["price"] > 0]

    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print("[3/3] Done.")
    print("Rows saved:", len(df))
    print("Saved to:", args.out)

if __name__ == "__main__":
    main()
