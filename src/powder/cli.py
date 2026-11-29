"""Command-line entry point: `uv run powder <command>`."""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta

from powder import db, envfile, ingest
from powder.config import load_config


def _date(s: str) -> date:
    return date.fromisoformat(s)


def main(argv: list[str] | None = None) -> None:
    envfile.load()  # secrets such as POWDER_DISCORD_WEBHOOK, from the git-ignored .env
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
    sub.add_parser(
        "validate-truth", help="measure depth-gain undercount vs a manual snowboard (0.4 MB)"
    )
    sub.add_parser("explain", help="fit v2 on all data and print what it learned")
    sub.add_parser("build-site", help="render the static site into site/")
    al = sub.add_parser("alert", help="send Discord powder-watch alerts for live forecasts")
    al.add_argument("--dry-run", action="store_true", help="print alerts without sending")
    sub.add_parser("update", help="daily job: latest data, site, and alerts if configured")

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
    elif args.cmd == "validate-truth":
        from powder import validate

        print(validate.text(validate.run(con, cfg), cfg.settings.powder_threshold_in))
    elif args.cmd == "explain":
        from powder import model, scoring

        wide = scoring.training_table(con, cfg)
        fitted = model.fit(wide, cfg)
        print(f"Trained on {len(wide)} rows, {int(wide['outcome'].sum())} powder days.")
        print("Standardised coefficients (log-odds change per 1 std of each input):")
        print(fitted.coefficients().to_string(index=False, float_format="{:+.3f}".format))
    elif args.cmd == "build-site":
        from powder import site

        print(f"Wrote {site.build(con, cfg)}")
    elif args.cmd == "alert":
        _alert(con, cfg, dry_run=args.dry_run)
    elif args.cmd == "update":
        from powder import alerts, site

        ingest.backfill_observations(con, cfg, date.today() - timedelta(days=14), date.today())
        ingest.backfill_forecasts(con, cfg, date.today() - timedelta(days=10), yesterday)
        ingest.ingest_live(con, cfg)
        print(f"Wrote {site.build(con, cfg)}")
        _alert(con, cfg, dry_run=alerts.webhook_from_env() is None)


def _alert(con, cfg, dry_run: bool) -> None:
    from powder import alerts, live

    pending = alerts.pending(con, cfg, live.live_probabilities(con, cfg))
    webhook = alerts.webhook_from_env()
    if not pending:
        print("No new powder alerts.")
    elif dry_run or webhook is None:
        if webhook is None and not dry_run:
            print(f"{alerts.WEBHOOK_ENV} is not set; showing alerts instead of sending.")
        for a in pending:
            print(a.message(), end="\n\n")
    else:
        print(f"Sent {alerts.send(con, pending, webhook)} alert(s) to Discord.")


if __name__ == "__main__":
    main()
