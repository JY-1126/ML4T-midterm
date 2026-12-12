"""v2 共用：setup_v2.yaml、輸出路徑、帳本與執行紀錄（與 v1 共用同一份 research_ledger.csv / run_log.csv）。

v2 只讀到驗證期結束（2024-10-31）：所有 v2 程式一律 load(VAL_END)，holdout 讀不到。
"""
import csv
import os
from datetime import datetime

import pandas as pd
import yaml

from src.config import CACHE, DATA, ROOT, VAL_END, VAL_START, _js, git_commit, snapshot

V2 = yaml.safe_load(open(ROOT / "setup_v2.yaml", encoding="utf-8"))
OUT2 = ROOT / "results" / "v2"
FIG2 = OUT2 / "figures"
CACHE2 = CACHE / "v2"
for p in (OUT2, FIG2, CACHE2):
    p.mkdir(parents=True, exist_ok=True)
WIN = f"{VAL_START.date()}~{VAL_END.date()}"
DRY = os.environ.get("V2_DRY") == "1"  # 除錯：紀錄寫到 cache，不進正式帳本
RUNLOG = (CACHE2 / "dry_run_log.csv") if DRY else (ROOT / "run_log.csv")
LEDGER = (CACHE2 / "dry_ledger.csv") if DRY else (ROOT / "research_ledger.csv")


def log_run2(stage: str, config, metrics, decision: str = "", gate: str = "", window: str = WIN) -> str:
    run_id = f"v2_{stage}-{datetime.now():%Y%m%d%H%M%S%f}"[:-3]
    with open(RUNLOG, "a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([run_id, f"{datetime.now():%Y-%m-%d %H:%M:%S}", f"v2_{stage}", git_commit(),
                                 snapshot(DATA / "prices.parquet"), V2["setup_version"], _js(config), window,
                                 _js(metrics), decision, gate])
    return run_id


def ledger2(family: str, trial: str, run_id: str, choice: str, metric: str, value, decision: str,
            gate: str = "", notes: str = "", window: str = WIN):
    with open(LEDGER, "a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([V2["strategy"], family, trial, run_id, f"{datetime.now():%Y-%m-%d %H:%M:%S}",
                                 choice, window, metric, "" if value is None else round(float(value), 6),
                                 decision, gate, notes])


def save2(df: pd.DataFrame, name: str, index: bool = False, floatfmt: str = ".3f"):
    df.to_csv(OUT2 / f"{name}.csv", index=index, encoding="utf-8-sig")
    (OUT2 / f"{name}.md").write_text(df.to_markdown(index=index, floatfmt=floatfmt), encoding="utf-8")
