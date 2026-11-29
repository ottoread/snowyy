"""Command-line entry point: `uv run powder <command>`."""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta

from powder import db, ingest
from powder.config import load_config


def _date(s: str) -> date:
    return date.fromisoformat(s)


def main(argv: list[str] | None = None) -> None:
    yesterday = date.today() - timedelta(days=1)
    p = argparse.ArgumentParser(prog="powder", description=__doc__)
    p.add_argument("--config", default=None, help="path to resorts.yaml")
    p.add_argument("--db", default=str(db.DEFAULT_DB), help="path to DuckDB file")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    bf = sub.add_parser("backfill-forecasts", help="archived model runs for backtesting")
    bf.add_argument("--start", type=_date, default=None, help="default: backtest_start")
    bf.add_argument("--end", type=_date, default=yesterday)
    bf.add_argument("--resort", action="append", help="limit to resort id (repeatable)")

    bo = sub.add_parser("backfill-obs", help="snow sensor history")
    bo.add_argument("--start", type=_date, default=None, help="default: climatology_start")
    bo.add_argument("--end", type=_date, default=date.today())

    sub.add_parser("ingest-live", help="today's 7-day forecast from every model")
    sub.add_parser("check-alignment", help="test which day each sensor reading belongs to")
    sub.add_parser("score", help="backtest and print scores")
    sub.add_parser("build-site", help="render the static site into site/")
    sub.add_parser("update", help="daily job: latest obs + live forecast + score + site")

    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s"
    )
    cfg = load_config(args.config) if args.config else load_config()
    con = db.connect(args.db)

    if args.cmd == "backfill-forecasts":
        start = args.start or cfg.settings.backtest_start
        resorts = [cfg.resort(r) for r in args.resort] if args.resort else None
        n = ingest.backfill_forecasts(con, cfg, start, args.end, resorts)
        print(f"Stored {n} archived forecast rows.")
    elif args.cmd == "backfill-obs":
        n = ingest.backfill_observations(
            con, cfg, args.start or cfg.settings.climatology_start, args.end
        )
        print(f"Stored {n} observation rows.")
    elif args.cmd == "ingest-live":
        print(f"Stored {ingest.ingest_live(con, cfg)} live forecast rows.")
    elif args.cmd == "check-alignment":
        from powder import scoring

        print(scoring.alignment_check(con, cfg).to_string(index=False))
    elif args.cmd == "score":
        from powder import scoring

        print(scoring.text_summary(scoring.run_backtest(con, cfg)))
    elif args.cmd == "build-site":
        from powder import site

        print(f"Wrote {site.build(con, cfg)}")
    elif args.cmd == "update":
        from powder import site

        ingest.backfill_observations(con, cfg, date.today() - timedelta(days=14), date.today())
        ingest.backfill_forecasts(con, cfg, date.today() - timedelta(days=10), yesterday)
        ingest.ingest_live(con, cfg)
        print(f"Wrote {site.build(con, cfg)}")


if __name__ == "__main__":
    main()
